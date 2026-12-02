"""Authenticate a saved post-effect plan for an already consumed source slot.

The ladder slot was opened on the pre-effect input. The saved plan has the
effect's output records and prepared streams, and therefore its effective
content key must differ. This is not a second source or mix attempt.
"""
import hashlib,json
from pathlib import Path
from superdj_rebuild.errors import ServiceBlocked


def _reject(message):
    raise ServiceBlocked('Completed source continuation: '+message,producer_started=False)


def _sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def _read(path):return json.loads(Path(path).read_text('utf8'))


def validate(root,saved,pair,active,identity):
    root=Path(root);receipt=root/'COMPLETED_SOURCE_MIX_RESUME_EPOCH29.json'
    if not receipt.is_file():_reject('no pinned post-effect snapshot')
    proof=_read(receipt)
    if (proof['pair']!=list(pair) or proof['rank']!=active['rank'] or
        proof['pre_effect_candidate_sha256']!=active['candidate_sha256'] or
        active['audio_attempts']!=1):_reject('original slot does not match')
    original=root/proof['snapshot_relative_path']
    tool=root/'tool_cache'/('tool-'+proof['source_effect_sha256']+'.json')
    if _sha(original)!=proof['snapshot_sha256'] or _sha(tool)!=proof['tool_receipt_sha256']:_reject('snapshot or completed effect receipt changed')
    expected=_read(original)
    # The only new field at this boundary is the explicit original mix-only
    # continuation directive. All sources, sections, edge clocks, methods and
    # prechecks must be identical to the actual captured post-effect state.
    disk=_read(root/'selected_plan.json')
    if {k:x for k,x in disk.items() if k!='resume_exact_mix_pairs'}!=expected:_reject('effective selected plan is not the preserved snapshot')
    # _plan_initial aliases item['precheck'] and updates candidate_sha256
    # to the effective input key *in memory*, for every selected pair, before
    # calling this function. It does not update any other snapshot field.
    # Compare the complete on-disk snapshot above and all in-memory fields
    # except precisely these freshly computed keys, not any acoustic evidence.
    from copy import deepcopy
    working=deepcopy(saved)
    if working.get('resume_exact_mix_pairs')!=[list(pair)]:_reject('unexpected continuation directives')
    working.pop('resume_exact_mix_pairs')
    for w,e in zip(working['selected'],expected['selected'],strict=True):
        if w['pair']!=e['pair']:_reject('selected order changed')
        w['precheck']['candidate_sha256']=e['precheck']['candidate_sha256']
    if working!=expected:_reject('effective runtime plan changed outside computed candidate keys')
    item=next((x for x in expected['selected'] if x['pair']==list(pair)),None)
    if not item or item['processing_sha256']!=active['candidate_sha256'] or item['node']['rank']!=active['rank']:_reject('selected slot changed')
    if item['method']['pitch_source']!=proof['effect_source'] or item['node']['semitones']!=proof['semitones']:_reject('source effect parameters changed')
    record,prepared,effect=_read(tool);source=proof['effect_source']
    if (record!=next(r for r in expected['records'] if r['id']==source) or
        prepared!=expected['prepared'][source] or effect['output_sha256']!=proof['output_sha256']):_reject('saved effective input is not the completed effect output')
    if set(effect['output_sha256'])!={'path','vocal_path','drum_path'}:_reject('incomplete whole-source effect')
    # The caller already verified all saved effective source bytes against
    # immutable source and tool witnesses. Keep the original consumed slot
    # identity, with the separately recorded effective post-effect content key.
    return dict(original_candidate_sha256=active['candidate_sha256'],effective_candidate_sha256=identity,source_effect_sha256=proof['source_effect_sha256'],all_source_bytes_verified_by_plan_initial=True,source_processing_repeated=False)
