"""Byte-exact cold storage for immutable, witnessed prepared source streams.

Whole files are compressed losslessly and verified against the ORIGINAL WAV
container hash using the existing pinned media runner. No output is accepted
on PCM equality alone. All producer/child/resource gates remain in force.
Only exact raw duplicates are later released at closed physical boundaries.
"""
from pathlib import Path
from collections import OrderedDict,Counter
import json,hashlib,time,os

V=Path(__file__).resolve().parent
PLAN=V/'COLD_BASELINE_PLAN.json'
_plan=None;_media=None;_hot=OrderedDict();METRICS=Counter()

def sha(path):
    with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()

def load():
    global _plan
    if _plan is not None:return _plan
    if not PLAN.is_file():return None
    value=json.loads(PLAN.read_text('utf8'))
    if value['schema']!='immutable_prepared_cold_storage.v1' or value['max_hot_sources']!=5:raise RuntimeError('Invalid cold-source contract')
    for key,name in (('preparation_sha256','PREPARATION_COMPLETE.json'),('adoption_sha256','input_adoption.json'),('adopted_prepared_sha256','adopted_prepared.json')):
        if sha(V/name)!=value[key]:raise RuntimeError('Original prepared-source authority changed')
    request=json.loads((V/'BUILD_REQUEST.json').read_text('utf8'))
    if request['source_order']!=value['order']:raise RuntimeError('Cold source order changed')
    original=json.loads((V/'PREPARATION_COMPLETE.json').read_text('utf8'))['outputs'];adopted=json.loads((V/'adopted_prepared.json').read_text('utf8'));adoption=json.loads((V/'input_adoption.json').read_text('utf8'))
    expected={}
    for row in original:
        p=Path(row['path']);assert p.is_relative_to(V/'source_preparation')
        canonical=Path(adoption['canonical_work'])/'source_preparation'/p.relative_to(V/'source_preparation')
        assert str(canonical)==adopted[row['id']][row['role']]
        expected[str(canonical)]=dict(source_id=row['id'],role=row['role'],sha256=row['sha256'])
    if value['files']!=expected:raise RuntimeError('Cold input list is not the exact adopted preparation witness')
    _plan=value;return value

def managed(path):
    value=load();return bool(value and str(Path(path))in value['files'])

def log(event,**data):
    with (V/'COLD_BASELINE_STORAGE.jsonl').open('a',encoding='utf8')as out:
        out.write(json.dumps(dict(event=event,epoch=time.time(),**data),ensure_ascii=False)+'\n');out.flush();os.fsync(out.fileno())

def valid_row(path,row):
    value=load();expected=value['files'][str(path)]
    if row.get('codec')!='wavpack_exact_wave_v1' or row.get('verified_full_original_bytes')is not True or row['sha256']!=expected['sha256']:
        return False
    return Path(row['archive']).is_relative_to(V/'result_archives') and Path(row['archive']).suffix=='.wv'

def existing_archive(path,row,media):
    from wavpack_archives import closed_archive
    from result_archive import safe
    if not valid_row(path,row):raise RuntimeError('Cold baseline archive does not match original prepared bytes')
    media.slot.verify();media.slot.dispatch.assert_children_finished()
    archive=safe(row['archive']);proof=closed_archive(archive,row['archive_sha256'])
    if proof is None:raise RuntimeError('Cold baseline archive is not exclusively readable')
    return proof

def release_raw(path,row,media):
    from postpremix_release import witness
    import result_archive as store
    from sealed_input_archives import _open
    path=store.safe(Path(path))
    if not path.is_file():return 0
    if _open.get(str(path)):return 0
    existing_archive(path,row,media)
    media.admission('closed_cold_prepared_duplicate_metadata',dict(maximum_new_bytes=16384,peak_ram_bytes=16*1024**2,finishing_bytes=0))
    proof=witness(path)
    if proof['sha256']!=row['sha256']or proof['stat'][0]!=row['bytes']:raise RuntimeError('Prepared cold raw duplicate changed')
    if store.rd().get(str(path))!=row:raise RuntimeError('Cold storage manifest changed')
    event=dict(path=str(path),source_id=load()['files'][str(path)]['source_id'],raw_sha256=row['sha256'],archive=row['archive'],archive_sha256=row['archive_sha256'],raw_size=row['bytes'],exclusive_closed_witness=proof)
    log('before_exact_raw_release',**event)
    stat=path.stat()
    if [stat.st_size,stat.st_mtime_ns,stat.st_dev,stat.st_ino]!=proof['stat']:raise RuntimeError('Prepared raw changed before retirement')
    path.unlink();METRICS['raw_duplicates_released']+=1;METRICS['raw_bytes_released']+=row['bytes'];log('exact_raw_released',**event)
    return row['bytes']

def archive_one(path,media):
    from postpremix_release import witness
    from wavpack_archives import closed_archive
    import result_archive as store
    path=store.safe(Path(path));value=load();expected=value['files'][str(path)];rows=store.rd();prior=rows.get(str(path))
    bases={x.get('base_logical')for x in rows.values()if x.get('base_logical')}
    if (V/'WV_EXACT_DELTA_BASES.json').exists():bases.update(x['path']for x in json.loads((V/'WV_EXACT_DELTA_BASES.json').read_text('utf8')).values())
    if str(path)in bases:return 0  # a required raw delta basis remains untouched
    if prior:
        if not valid_row(path,prior):
            if path.is_file():return 0
            raise RuntimeError('An unsupported cold baseline archive cannot replace its input')
        if not path.is_file():return 0
        return release_raw(path,prior,media)
    if not path.is_file():raise RuntimeError('Cold source disappeared without an exact archive')
    media.slot.verify();media.slot.dispatch.assert_children_finished();proof=witness(path);size=proof['stat'][0]
    if proof['sha256']!=expected['sha256']:raise RuntimeError('Cold source differs from original adopted preparation')
    target=store.ROOT/(expected['sha256']+'.wv');store.safe(target);created=not target.exists();began=time.monotonic()
    if created:
        # Same conservative bound as the existing pinned WAV encoder. A second
        # full-size verification file is not created; the original media
        # runner captures the complete container bytes from stdout instead.
        media.run('wavpack',['--no-threads','-q','-m','-v','-l',path,target],stage='lossless_cold_prepared_encode',dependencies=[path],estimate=dict(maximum_new_bytes=size+1048576,peak_ram_bytes=128*1024**2,finishing_bytes=0))
    else:
        # An archive produced in an earlier interrupted stage counts only if
        # its actual complete output bytes are verified below.
        if not target.is_file():raise RuntimeError('Cold archive output path is not a regular file')
    raw=media.run('wvunpack',['--no-threads','-q','-l',target,'-'],stage='lossless_cold_prepared_full_container_verify',dependencies=[target,path],estimate=dict(maximum_new_bytes=16384,peak_ram_bytes=max(512*1024**2,3*size+128*1024**2),finishing_bytes=0))
    actual=len(raw.stdout)==size and hashlib.sha256(raw.stdout).hexdigest()==expected['sha256'];del raw
    if not actual or sha(path)!=expected['sha256']:raise RuntimeError('Cold WAV entire-container verification failed; raw retained')
    archive_hash=sha(target);stat=closed_archive(target,archive_hash)
    if stat is None:raise RuntimeError('New archive is not closed')
    if stat[0]>=size:
        # Never remove an existing shared archive merely to reclaim space.
        if created and not any(x.get('archive')==str(target)for x in store.rd().values()):
            media.slot.verify();media.slot.dispatch.assert_children_finished();assert closed_archive(target,archive_hash)==stat;target.unlink()
        return 0
    media.admission('lossless_cold_prepared_manifest',dict(maximum_new_bytes=2*(store.MANIFEST.stat().st_size if store.MANIFEST.exists()else 0)+65536,peak_ram_bytes=16*1024**2,finishing_bytes=0))
    row=dict(archive=str(target),codec='wavpack_exact_wave_v1',sha256=expected['sha256'],bytes=size,archive_sha256=archive_hash,archived_epoch=time.time(),verified_full_original_bytes=True,cold_prepared_source_id=expected['source_id'],verification='entire original WAV bytes from pinned WavPack decode stdout')
    rows=store.rd()
    if str(path)in rows:raise RuntimeError('Concurrent archive binding change')
    rows[str(path)]=row;store.save(rows)
    METRICS['new_archives']+=int(created);METRICS['archive_checks']+=1;METRICS['compression_milliseconds']+=round((time.monotonic()-began)*1000)
    log('verified_lossless_cold_archive',source_id=expected['source_id'],path=str(path),archive=str(target),raw_bytes=size,archive_bytes=stat[0],seconds=time.monotonic()-began,full_original_bytes_verified=True)
    released=release_raw(path,row,media)
    return released-stat[0]if released else 0

def install_and_compact(media):
    global _media
    value=load()
    if value is None:return
    _media=media;_hot.clear()
    for identity in value['initial_keep_ids']:_hot[identity]=None
    began=time.monotonic();saved=0;n=0
    candidates=[Path(p)for p,meta in value['files'].items()if meta['source_id']not in _hot and Path(p).is_file()]
    for p in sorted(candidates,key=lambda x:x.stat().st_size):
        saved+=archive_one(p,media);n+=1
        if n%6==0:print('Verified cold baseline streams handled:',n,'/',len(candidates),flush=True)
    log('cold_startup_completed',streams_handled=n,net_bytes_released=saved,seconds=time.monotonic()-began,new_music_attempts=0)

def touched(path):
    value=load()
    if not value:return
    item=value['files'].get(str(Path(path)))
    if item:
        identity=item['source_id'];_hot[identity]=None;_hot.move_to_end(identity)

def before_id(identity,session=None):
    value=load()
    if not value or _media is None or identity not in value['order']:return
    _hot[identity]=None;_hot.move_to_end(identity)
    while len(_hot)>value['max_hot_sources']:
        victim=next(k for k in _hot if k!=identity)
        # Physical unit boundary only, no live readers or external children.
        paths=[Path(logical)for logical,item in value['files'].items()if item['source_id']==victim and Path(logical).is_file()]
        if paths and session is not None:session.release_workers()
        for p in paths:archive_one(p,_media)
        _hot.pop(victim);METRICS['cold_source_evictions']+=1

def prepare_paths(paths,session,identity=None):
    value=load()
    if not value:return
    if identity is not None:before_id(identity,session)
    prepared=[Path(p)for p in paths if p and managed(p)]
    for p in prepared:
        before_id(value['files'][str(p)]['source_id'],session)
        if not p.is_file():
            import result_archive
            result_archive.ensure(p,session)
            if not p.is_file():raise RuntimeError('Exact cold input restore did not materialize the WAV')
            METRICS['explicit_physical_restores']+=1

def before_assembly(session=None):
    value=load()
    if not value or _media is None:return
    if session is not None:session.release_workers()
    for logical in value['files']:
        if Path(logical).is_file():archive_one(Path(logical),_media)
    _hot.clear();log('cold_sources_closed_before_assembly',new_music_attempts=0,original_assembly_admission_still_required=True)
