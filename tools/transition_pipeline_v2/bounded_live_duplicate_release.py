"""Release only closed, byte-verified raw duplicates until admission can fit.

All original WAV bytes remain in their exact WavPack archive. An explicitly
protected current source, active reader, restore operation or delta base is
never evicted. No new encode, DSP, refusal or resource-limit change occurs.
"""
from pathlib import Path
import json,os,time

V=Path(__file__).resolve().parent


def release(media,required,keep=()):
    import result_archive as store
    from wavpack_archives import closed_archive
    from postpremix_release import witness
    from sealed_input_archives import _open
    from live_audio_inputs import _restoring
    rows=store.rd();keep=set(map(str,keep))|set(_open)|set(_restoring)
    keep.update(r.get('base_logical')for r in rows.values()if r.get('base_logical'))
    old=V/'WV_EXACT_DELTA_BASES.json'
    if old.is_file():keep.update(r['path']for r in json.loads(old.read_text('utf8')).values())
    candidates=[]
    for path,row in rows.items():
        p=Path(path)
        if path in keep or not p.is_file()or p.suffix!='.wav' or row.get('codec')!='wavpack_exact_wave_v1' or row.get('verified_full_original_bytes')is not True:continue
        if p.resolve()!=p or not p.is_relative_to(V/'working'):raise RuntimeError('Exact raw duplicate escaped its owned workspace')
        candidates.append((p,row))
    released=0;count=0
    for p,row in sorted(candidates,key=lambda x:(-x[1]['bytes'],str(x[0]))):
        if released>=required:break
        key=str(p)
        if _open.get(key)or _restoring.get(key):continue
        media.slot.verify();media.slot.dispatch.assert_children_finished()
        if store.rd().get(key)!=row:raise RuntimeError('Exact archived raw binding changed')
        if closed_archive(row['archive'],row['archive_sha256'])is None:continue
        try:proof=witness(p)
        except (OSError,PermissionError):continue
        if proof['sha256']!=row['sha256']or proof['stat'][0]!=row['bytes']:raise RuntimeError('Exact raw duplicate changed')
        media.admission('bounded_live_exact_duplicate_release_metadata',dict(maximum_new_bytes=16384,peak_ram_bytes=16*1024**2,finishing_bytes=0))
        event=dict(epoch=time.time(),path=key,archive=row['archive'],archive_sha256=row['archive_sha256'],raw_sha256=row['sha256'],stat=proof['stat'],every_original_WAV_byte_retained=True,no_audio_recalculated=True)
        with(V/'BOUNDED_LIVE_EXACT_DUPLICATES.jsonl').open('a',encoding='utf8')as journal:
            journal.write(json.dumps(dict(event='before_release',**event))+'\n');journal.flush();os.fsync(journal.fileno())
            media.slot.verify();st=p.stat();assert [st.st_size,st.st_mtime_ns,st.st_dev,st.st_ino]==proof['stat'];p.unlink()
            journal.write(json.dumps(dict(event='released',**event))+'\n');journal.flush();os.fsync(journal.fileno())
        released+=row['bytes'];count+=1
    if count:print('Released closed exact restored duplicates before native reservation:',count,flush=True)
    return released
