"""Bounded, lossless WavPack transcode of immutable cold source streams.

Only the storage representation changes. The pinned decoder returns the entire
original WAV container, which must match the original byte digest and length
before the old verified archive can be replaced. Every admission remains active.
"""
from pathlib import Path
from collections import defaultdict
import hashlib,json,os,time

V=Path(__file__).resolve().parent


def sha(path):
    with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()


def run(media,*,target=650_000_000,minimum=350_000_000,maximum=190,seconds=2400):
    from superdj_rebuild.errors import ServiceBlocked
    import result_archive as store
    from wavpack_archives import closed_archive
    media.slot.verify();media.slot.dispatch.assert_children_finished()
    manifest=store.rd();groups=defaultdict(list)
    for logical,row in manifest.items():groups[row['archive']].append(logical)
    protected={r.get('base_logical')for r in manifest.values()if r.get('base_logical')}
    bases=V/'WV_EXACT_DELTA_BASES.json'
    if bases.is_file():protected.update(r['path']for r in json.loads(bases.read_text('utf8')).values())
    special=[]
    for name in ('WV_EXACT_DELTA_BASES.json','RETAINED_WAVE_RESTORE_EPOCH12.json','ORPHAN_EXACT_WAV_RECOVERED.json','ORPHAN_EXACT_WAV_RECOVERY.json','RETAINED_DECODER_CONTINUATION.json','RETAINED_DECODER_CONTINUATION_EPOCH18.json','RETAINED_DECODER_CONTINUATION_EPOCH20.json'):
        p=V/name
        if p.is_file():special.append(p.read_text('utf8'))
    eligible=[]
    for old,names in groups.items():
        p=Path(old);rows=[manifest[n]for n in names]
        if not all(r.get('codec')=='wavpack_exact_wave_v1'and r.get('verified_full_original_bytes')is True and r.get('cold_prepared_source_id')and not r.get('recompression_verified_v1')for r in rows):continue
        if any(n in protected for n in names)or any(old.replace('\\','\\\\') in x for x in special):continue
        if any(Path(n).is_file()for n in names):continue # only cold, closed copies
        if not all(any(k in Path(n).parts for k in ('source_preparation','source_stems'))for n in names):continue
        if len({(r['sha256'],r['bytes'],r['archive_sha256'])for r in rows})!=1:raise RuntimeError('Unexpected shared full archive identity')
        p=store.safe(p);assert p.parent==V/'result_archives'and p.suffix=='.wv'
        if not p.is_file():raise RuntimeError('Original cold representation is missing')
        eligible.append((p.stat().st_size,p,tuple(names),rows[0]))
    # Largest cold files first, one verified transcode at a time.
    eligible.sort(key=lambda x:(-x[0],str(x[1])))
    journal=V/'BOUNDED_LOSSLESS_RECOMPRESSION.jsonl';saved=0;done=0;began=time.monotonic()
    with journal.open('a',encoding='utf8')as log:
        def event(**row):log.write(json.dumps(dict(epoch=time.time(),**row),ensure_ascii=False)+'\n');log.flush();os.fsync(log.fileno())
        for old_size,old,names,first in eligible:
            if saved>=target or done>=maximum or time.monotonic()-began>=seconds:break
            media.slot.verify();media.slot.dispatch.assert_children_finished();rows=store.rd()
            if any(rows.get(n)!=manifest[n]for n in names):raise RuntimeError('Cold archive mapping changed')
            old_stat=closed_archive(old,first['archive_sha256'])
            if old_stat is None:continue
            raw_size=first['bytes'];new=store.safe(old.with_name('dense-'+first['sha256']+'.wv'))
            try:media.admission('lossless_recompression_reservation',dict(maximum_new_bytes=raw_size+1048576,peak_ram_bytes=256*1024**2,finishing_bytes=0))
            except ServiceBlocked:break
            started=time.monotonic()
            if not new.exists():
                media.run('wavpack',['--no-threads','-q','-m','-v','-l','-hh','-x1',old,new],stage='lossless_cold_archive_transcode',dependencies=[old],estimate=dict(maximum_new_bytes=raw_size+1048576,peak_ram_bytes=256*1024**2,finishing_bytes=0))
            if not new.is_file():raise RuntimeError('Missing provisional dense archive')
            new_hash=sha(new);new_stat=closed_archive(new,new_hash)
            if new_stat is None:raise RuntimeError('New archive was not closed')
            if new_stat[0]>=old_size:
                event(event='nonreducing_transcode_discarded',old=str(old),new=str(new),old_bytes=old_size,new_bytes=new_stat[0]);media.slot.verify();assert closed_archive(new,new_hash)==new_stat;new.unlink();done+=1;continue
            output=media.run('wvunpack',['--no-threads','-q','-l',new,'-'],stage='lossless_dense_full_original_container_verify',dependencies=[new,old],estimate=dict(maximum_new_bytes=16384,peak_ram_bytes=max(512*1024**2,3*raw_size+128*1024**2),finishing_bytes=0))
            ok=len(output.stdout)==raw_size and hashlib.sha256(output.stdout).hexdigest()==first['sha256'];del output
            if not ok:
                event(event='dense_transcode_refused_original_retained',old=str(old),new=str(new));media.slot.verify();assert closed_archive(new,new_hash)==new_stat;new.unlink();done+=1;continue
            media.slot.verify();media.slot.dispatch.assert_children_finished();assert closed_archive(old,first['archive_sha256'])==old_stat and closed_archive(new,new_hash)==new_stat
            event(event='before_exact_representation_replace',old=str(old),old_archive_sha256=first['archive_sha256'],new=str(new),new_archive_sha256=new_hash,original_wave_sha256=first['sha256'],original_wave_bytes=raw_size,logical_paths=list(names),old_bytes=old_size,new_bytes=new_stat[0],entire_original_WAV_verified=True)
            updated=dict(rows)
            for n in names:updated[n]={**rows[n],'archive':str(new),'archive_sha256':new_hash,'recompression_verified_v1':True,'recompression_previous_archive':str(old),'recompression_previous_sha256':first['archive_sha256']}
            media.admission('lossless_dense_archive_manifest',dict(maximum_new_bytes=2*store.MANIFEST.stat().st_size+65536,peak_ram_bytes=16*1024**2,finishing_bytes=0));store.save(updated)
            try:
                media.slot.verify();assert closed_archive(old,first['archive_sha256'])==old_stat;old.unlink()
            except BaseException:store.save(rows);raise
            saved+=old_size-new_stat[0];done+=1
            event(event='lossless_dense_archive_committed',old=str(old),new=str(new),raw_original_retained=True,reclaimed_bytes=old_size-new_stat[0],cumulative_reclaimed=saved,seconds=time.monotonic()-started,new_musical_attempts=0)
            if done%5==0:print('Exact cold archive transcodes:',done,'net reclaimed:',saved,flush=True)
        event(event='bounded_recompression_finished',processed=done,reclaimed_bytes=saved,seconds=time.monotonic()-began,eligible=len(eligible),minimum=minimum,new_musical_attempts=0)
    if saved<minimum:raise ServiceBlocked('Verified lossless compaction did not recover sufficient headroom; no new native stage started',producer_started=False)
    return saved
