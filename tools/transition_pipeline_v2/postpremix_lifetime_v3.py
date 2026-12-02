"""One supported, finishing-only lifetime boundary for a new build.

No source or accepted mix is deleted before `load_finishing_checkpoint`
passes on the complete PCM and all actual ladder acceptances are present.
Only this task's exact, closed lossless archives and witnessed raw working
duplicates are eligible. Original source music, final output, private
reports, native/overlap receipts, and ladder history are not candidates.

The caller supplies the existing live owner/admission and is responsible for
the explicit user authority for retirement. Never run this on a delivered set.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import hashlib
import json
import os
import time


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def rd(path):return json.loads(Path(path).read_text('utf8'))


def _stat(path):
    s=Path(path).stat();return [s.st_size,s.st_mtime_ns,s.st_dev,s.st_ino]


def _inside(path,root):
    p=Path(path);root=Path(root)
    if not p.is_absolute() or p.resolve()!=p or not p.is_relative_to(root)or p==root:raise ValueError('Retirement path escaped owned task')
    for ancestor in (p,*p.parents):
        if ancestor.exists()and getattr(ancestor.lstat(),'st_file_attributes',0)&0x400:raise ValueError('Retirement path is a reparse point')
        if ancestor==root:break
    return p


def archive_groups(rows,root):
    """Pure exact alias grouping. Every original logical row stays recorded."""
    root=Path(root);groups=defaultdict(dict)
    for logical,row in rows.items():
        p=_inside(logical,root/'working');a=_inside(row['archive'],root/'result_archives')
        if a.parent!=root/'result_archives' or a.suffix not in('.wv','.zip') or row.get('verified_full_original_bytes')is not True or not row.get('sha256'):
            raise ValueError('Unverified or unsupported completed source archive')
        groups[str(a)][str(p)]=row
    for a,aliases in groups.items():
        hashes={r['archive_sha256']for r in aliases.values()}
        if len(hashes)!=1:raise ValueError('Conflicting archive witness')
        yield dict(kind='closed_completed_source_archive',path=a,sha256=next(iter(hashes)),aliases=aliases)


def closed_blob(path,expected,root):
    """Same exclusive original-container SHA witness (including block ZIP)."""
    import ctypes,msvcrt
    from postpremix_release import K
    q=_inside(path,Path(root)/'result_archives')
    if q.parent!=Path(root)/'result_archives' or q.suffix not in('.wv','.zip'):raise ValueError('Unexpected archive')
    h=K.CreateFileW(str(q),0x80000000,0,None,3,0x08000000,None)
    if h==ctypes.c_void_p(-1).value:raise OSError('Closed source archive still has a reader')
    fd=None
    try:
        buf=ctypes.create_unicode_buffer(32768);n=K.GetFinalPathNameByHandleW(h,buf,len(buf),0)
        if not n or n>=len(buf):raise ValueError('Cannot resolve archive handle')
        prefix=chr(92)*2+'?'+chr(92);name=buf.value[len(prefix):]if buf.value.startswith(prefix)else buf.value
        if Path(name).resolve()!=q:raise ValueError('Archive handle identity changed')
        fd=msvcrt.open_osfhandle(h,os.O_RDONLY|os.O_BINARY)
        with os.fdopen(fd,'rb',closefd=False)as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=expected:raise ValueError('Archive bytes changed')
        return _stat(q)
    finally:
        if fd is not None:os.close(fd)
        else:K.CloseHandle(h)


def _atomic(path,doc):
    path=Path(path);temp=path.with_suffix('.new')
    with temp.open('wb')as f:
        f.write(json.dumps(doc,ensure_ascii=False,sort_keys=True,allow_nan=False).encode('utf8'));f.flush();os.fsync(f.fileno())
    os.replace(temp,path)


def _event(stream,doc):
    stream.write(json.dumps(doc,ensure_ascii=False,allow_nan=False,sort_keys=True)+'\n');stream.flush();os.fsync(stream.fileno())


def validate_retirement_history(proof,journal):
    """Replay original ordered write-ahead receipts, never infer missing facts."""
    targets={t['path']:t for t in proof['targets']};before={};done=set()
    for row in journal:
        if row['event']in('before_completed_source_retirement','before_retirement_v3'):
            t=row['target'];path=t['path']
            if targets.get(path)!=t or path in before or path in done:raise ValueError('Unexpected retirement intent')
            before[path]=t
        elif row['event']=='retired':
            path=row['path']
            if path not in before or row['bytes']!=before[path]['stat'][0]or path in done:raise ValueError('Unwitnessed retirement completion')
            done.add(path);before.pop(path)
        else:raise ValueError('Unknown retirement event')
    return done,before


def release_for_finishing(root,state,lease,admission,*,read_state,authorized):
    """Execute only after the current normal source phase has fully completed.

    Authorized must be supplied by the actual owning workflow. Failure never
    enters the source renderer. All original phase/admission gates still run.
    """
    from superdj.checkpoints import load_finishing_checkpoint
    from superdj_rebuild.errors import ServiceBlocked
    import finishing_phase_lifetime,task_storage,result_archive as store
    from postpremix_release import witness
    root=Path(root).resolve(strict=True)
    if not authorized:raise ServiceBlocked('Automatic completed-source retirement lacks its direct owner authority',producer_started=False)
    if (root/'RESULT.json').exists():raise RuntimeError('Never retire from an already delivered task')
    def guard():lease.verify();lease.dispatch.assert_children_finished()
    guard();marker=rd(root/'complete_premix_checkpoint.json');checkpoint=_inside(marker['receipt'],root/'retained_finishing')
    original=load_finishing_checkpoint(checkpoint);render=original['rendered'];req=rd(root/'BUILD_REQUEST.json');order=req['source_order']
    if render['order']!=order or len(render['transitions'])!=len(order)-1 or original['receipt']['assembly_witness']!=state['receipt']['assembly_witness']:
        raise RuntimeError('Complete checkpoint/order changed')
    for pair in zip(order,order[1:]):
        if read_state(root/'ladders'/('_'.join(pair)+'.json'))['accepted'] is None:raise RuntimeError('Unaccepted source transition at finishing boundary')
    required=finishing_phase_lifetime.required(original)['required']
    intent=root/'POSTPREMIX_V3_RETIREMENT.json';log=root/'POSTPREMIX_V3_RETIREMENT.jsonl';complete=root/'POSTPREMIX_V3_RETIREMENT_COMPLETE.json'
    if complete.is_file():
        marker=rd(complete)
        if marker['proof_sha256']!=sha(intent)or marker['journal_sha256']!=sha(log)or marker['assembly_witness']!=original['receipt']['assembly_witness']:
            raise RuntimeError('Completed source lifetime receipt changed')
        return task_storage.check(required)
    if not intent.exists():
        try:return task_storage.check(required)
        except ServiceBlocked as error:
            if 'explicit own-work bound'not in str(error):raise
    checkpoint_hash=sha(checkpoint);premix=original['premix'].resolve();premix_hash=sha(premix)
    packet=rd(root/'REBUILD_PACKET.json');protected={premix,checkpoint,*(checkpoint.parent/name for name in original['receipt']['retained_metadata_sha256']),*(Path(r['path']).resolve()for r in rd(root/'records.json')),*(Path(x['path']).resolve()for x in packet['files'])}
    stamps={p:_stat(p)for p in protected if p.is_file()};ids={tuple(x[2:])for x in stamps.values()}
    def safe_target(t):
        p=_inside(t['path'],root)
        if p in protected or tuple(_stat(p)[2:])in ids:raise RuntimeError('Protected original/final artifact in retirement plan')
        if t['kind']=='closed_completed_source_archive':actual=closed_blob(p,t['sha256'],root)
        elif t['kind']=='closed_owned_source_wav':
            if not p.is_relative_to(root/'working')or p.suffix!='.wav':raise RuntimeError('Unowned raw audio candidate')
            w=witness(p)
            if w['sha256']!=t['sha256']:raise RuntimeError('Raw audio identity changed')
            actual=w['stat']
        else:raise RuntimeError('Unknown retirement scope')
        if actual!=t['stat']:raise RuntimeError('Closed artifact changed')
        return p
    archive_manifest_hash=sha(store.MANIFEST);rows=store.rd()
    if not intent.exists():
        import sealed_source_inputs,sealed_voice_regions
        retired={**sealed_source_inputs.retired_files(root),**sealed_voice_regions.retired_files(root)}
        targets=[]
        for t in archive_groups(rows,root):
            p=Path(t['path'])
            if not p.is_file():
                if all(retired.get(k)==v['sha256']for k,v in t['aliases'].items()):continue
                raise RuntimeError('Unexplained missing source archive')
            guard();t['stat']=closed_blob(p,t['sha256'],root);safe_target(t);targets.append(t)
        # A known raw duplicate can be reclaimed only with the original
        # byte-restoration ownership receipt, not because of its extension.
        ownership={}
        for q in (root/'BYTE_RESTORATION.json',*sorted((root/'epochs').glob('byte_restoration_before_*.json'))):
            if not q.is_file():continue
            data=rd(q)
            if data.get('state')!='completed':continue
            h=sha(q)
            for entry in data['roots']:
                if not entry.get('retired_temporary_owner'):continue
                base=_inside(entry['canonical'],root/'working')
                for item in entry['files']:
                    p=base/item['relative']
                    if p.suffix!='.wav' or not p.is_file()or p in protected:continue
                    _inside(p,base);ownership.setdefault(p,[]).append(dict(receipt=str(q),receipt_sha256=h,original=item,owner=entry['retired_temporary_owner']))
        for p,witnesses in ownership.items():
            guard();w=witness(p);good=[e for e in witnesses if e['original']['sha256']==w['sha256']and e['original']['bytes']==w['stat'][0]]
            if good:
                t=dict(kind='closed_owned_source_wav',path=str(p),sha256=w['sha256'],stat=w['stat'],ownership=good[0]);safe_target(t);targets.append(t)
        if not targets:raise ServiceBlocked('No additional closed verified source intermediates are eligible',producer_started=False)
        # Preserve the old exact resource guard and refuse a no-fit finishing
        # calculation before touching files. Metadata is small and admitted.
        current=task_storage.check();released=sum(t['stat'][0]for t in targets)
        if current['own_observed_bytes']-released+required>current['own_limit_bytes']:
            raise ServiceBlocked('Verified completed-source retirement cannot admit the original finish',producer_started=False)
        proof=dict(checkpoint=str(checkpoint),checkpoint_sha256=checkpoint_hash,premix=str(premix),premix_sha256=premix_hash,assembly_witness=original['receipt']['assembly_witness'],source_order=order,archive_manifest_sha256=archive_manifest_hash,targets=targets,source_rendering_must_never_restart=True)
        # No duplicate audio; write only compact receipts. The durable marker
        # precedes the first removal. This is bounded by the current admission.
        estimate=len(json.dumps(proof,ensure_ascii=False).encode('utf8'));admission('complete_premix_retirement_v3_metadata',dict(maximum_new_bytes=3*estimate+65536,peak_ram_bytes=32*1024**2,finishing_bytes=0));guard();_atomic(intent,proof)
    else:proof=rd(intent)
    if (proof['checkpoint_sha256'],proof['premix_sha256'],proof['archive_manifest_sha256'])!=(checkpoint_hash,premix_hash,archive_manifest_hash)or proof['source_order']!=order:
        raise RuntimeError('Resumed retirement evidence changed')
    history=[]
    if log.exists():
        with log.open(encoding='utf8')as stream:history=[json.loads(line)for line in stream if line.strip()]
    done,pending=validate_retirement_history(proof,history)
    with log.open('a',encoding='utf8')as f:
        for t in proof['targets']:
            path=t['path'];p=_inside(path,root)
            if path in done:
                if p.exists():raise RuntimeError('A retired artifact unexpectedly reappeared')
                continue
            guard()
            if sha(checkpoint)!=checkpoint_hash or sha(store.MANIFEST)!=archive_manifest_hash or any(_stat(q)!=stamp for q,stamp in stamps.items()):raise RuntimeError('Protected checkpoint changed during retirement')
            if path in pending and not p.exists():
                # An exact prior durable intent and observed absence after a
                # service interruption. No additional deletion or replay.
                _event(f,dict(event='retired',path=path,bytes=t['stat'][0],reconciled_prior_intent=True));continue
            p=safe_target(t)
            if path not in pending:_event(f,dict(event='before_retirement_v3',target=t,checkpoint_sha256=checkpoint_hash))
            guard()
            if _stat(p)!=t['stat']:raise RuntimeError('Closed source changed before retirement')
            p.unlink();_event(f,dict(event='retired',path=path,bytes=t['stat'][0]))
    guard()
    if sha(premix)!=premix_hash or load_finishing_checkpoint(checkpoint)['receipt']['assembly_witness']!=proof['assembly_witness']:
        raise RuntimeError('Complete premix changed after retirement')
    result=task_storage.check(required)
    with log.open(encoding='utf8')as stream:all_rows=[json.loads(line)for line in stream if line.strip()]
    done,outstanding=validate_retirement_history(proof,all_rows)
    if len(done)!=len(proof['targets'])or outstanding:raise RuntimeError('Incomplete completed-source lifetime journal')
    guard();_atomic(complete,dict(complete=True,proof_sha256=sha(intent),journal_sha256=sha(log),assembly_witness=proof['assembly_witness'],retired_count=len(done),source_rendering_must_never_restart=True))
    return result
