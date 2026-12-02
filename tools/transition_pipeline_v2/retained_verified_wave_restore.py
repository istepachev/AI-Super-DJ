"""Reconcile exactly returned archive bytes after a previous owner ended.

An OS identity registration failure remains a service failure in the original
dispatch journal. This uses the already independently verified full WAV bytes;
it neither declares the refused dispatch successful nor starts another tool.
"""
from pathlib import Path
import hashlib,json,time,os
V=Path(__file__).resolve().parent

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def run(media,lease):
    import result_archive as store
    from birth_observer import BirthFirstWindows
    from superdj_rebuild.dispatch import check_registry,read_checked
    from postpremix_release import witness
    from superdj_rebuild.errors import ServiceBlocked
    for specpath in V.glob('RETAINED_WAVE_RESTORE_*.json'):
        spec=json.loads(specpath.read_text('utf8'));proof=sha(specpath);receipt=V/('WAVE_RESTORATION_REUSED_'+proof[:16]+'.json')
        if receipt.exists():
            assert json.loads(receipt.read_text('utf8'))['proof_sha256']==proof
            continue
        lease.verify();observer=BirthFirstWindows();owner=spec['previous_owner']
        if not observer.finished(owner['process']) or sha(owner['control_path'])!=owner['control_sha256']:raise ServiceBlocked('Restoration owner not verified ended',producer_started=False)
        control=json.loads(Path(owner['control_path']).read_text('utf8'));check_registry(control['dispatch_registry'],control,observer)
        dispatch=Path(spec['dispatch']);assert dispatch.parent==Path(control['dispatch_registry']) and sha(dispatch)==spec['dispatch_sha256']
        row=read_checked(dispatch);assert row['status']=='closed' and row['process'] is None and row['details']=={'identity_registration_failed':True,'returncode':0}
        p=store.safe(spec['canonical']);target=store.safe(spec['returned_target']);archive=store.safe(spec['archive'])
        assert p.is_relative_to(V/'working') and target==p.with_suffix('.restore-incomplete.wav') and archive.is_relative_to(V/'result_archives')
        assert row['context']['stage']=='lossless_byte_archive_restore' and row['context']['command'][-2:]==[str(archive),str(target)]
        expected=store.rd().get(str(p));assert expected and all(expected[k]==spec[k] for k in ('archive','archive_sha256','sha256','bytes')) and expected['verified_full_original_bytes'] is True
        assert sha(archive)==spec['archive_sha256'] and not p.exists() and target.is_file()
        actual=witness(target);assert actual['sha256']==spec['sha256'] and actual['stat'][0]==spec['bytes']
        media.admission('reconcile_already_returned_exact_wave',dict(maximum_new_bytes=store.MANIFEST.stat().st_size+65536,peak_ram_bytes=16*1024**2,finishing_bytes=0))
        lease.verify();target.replace(p)
        assert sha(p)==spec['sha256'] and p.stat().st_size==spec['bytes']
        records=store.rd();records[str(p)]['restored_epoch']=time.time();store.save(records)
        value=dict(proof_sha256=proof,canonical=str(p),sha256=spec['sha256'],prior_dispatch_registration_failure_unchanged=True,additional_restore_processes=0)
        temp=receipt.with_suffix('.new')
        with temp.open('x',encoding='utf8') as f:json.dump(value,f,indent=2);f.flush();os.fsync(f.fileno())
        os.replace(temp,receipt)
