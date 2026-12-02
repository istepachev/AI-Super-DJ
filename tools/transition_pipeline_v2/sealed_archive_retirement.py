"""Retire only verified unreferenced sealed archive drafts; retain all receipts.

The caller must establish the immutable fixed-prefix and exact reference
inventory, and acquire the user's explicit authority. No PCM processing,
musical decision, accepted waveform or guard is changed here.
"""
from pathlib import Path
import json,os,time

def retire(root,targets,*,kind,guard,admission,context,authority):
    import result_archive as store
    from wavpack_archives import closed_archive
    V=Path(root).resolve();assert kind in ('native','source_effect') and authority
    prefix='SEALED_DRAFT_RETIREMENT_'if kind=='native'else'SEALED_EFFECT_ARCHIVE_RETIREMENT_'
    intent='before_sealed_unused_draft_retirement'if kind=='native'else'before_sealed_unused_effect_retirement'
    journal=V/(prefix+str(time.time_ns())+'.jsonl');removed=0;released=0
    if not targets:return dict(removed=0,released_bytes=0,receipt=None)
    guard();admission('verified_sealed_draft_retirement_metadata',dict(maximum_new_bytes=max(8*1024**2,3*store.MANIFEST.stat().st_size),peak_ram_bytes=32*1024**2,finishing_bytes=0))
    with journal.open('x',encoding='utf8')as log:
        for proof in targets:
            guard();archive=store.safe(Path(proof['archive']));assert archive.parent==V/'result_archives'and archive.resolve()==archive and archive.suffix=='.wv'
            assert closed_archive(archive,proof['archive_sha256'])==proof['stat'];rows=store.rd()
            assert set(proof['rows'])==set(proof['logical_paths']) and all(rows[k]==v for k,v in proof['rows'].items())
            assert all(not Path(k).is_file()for k in proof['logical_paths'])
            remaining={k:v for k,v in rows.items()if k not in proof['logical_paths']}
            assert not any(r['archive']==str(archive)or r.get('base_logical')in proof['logical_paths']for r in remaining.values())
            for k,row in proof['rows'].items():
                p=Path(k);assert p.is_relative_to(V/'working') and row.get('verified_full_original_bytes') is True
                if kind=='native':assert any(x.startswith('actual_')for x in p.parts)
                else:assert p.name.startswith('pitch-')
            log.write(json.dumps(dict(event=intent,proof=proof,context=context,current_explicit_human_approval=authority),ensure_ascii=False)+'\n');log.flush();os.fsync(log.fileno())
            store.save(remaining)
            try:
                guard();stat=archive.stat();assert [stat.st_size,stat.st_mtime_ns,stat.st_dev,stat.st_ino]==proof['stat'];archive.unlink()
            except BaseException:store.save(rows);raise
            log.write(json.dumps(dict(event='retired',archive=str(archive),bytes=proof['stat'][0],retained_native_receipt_history=True,retained_tool_receipt_history=True,accepted_or_referenced_audio_retired=False),ensure_ascii=False)+'\n');log.flush();os.fsync(log.fileno())
            released+=proof['stat'][0];removed+=1
    return dict(removed=removed,released_bytes=released,receipt=str(journal))
