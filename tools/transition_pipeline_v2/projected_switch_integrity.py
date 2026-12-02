"""Prospective loop geometry is not authorization to produce a native cut."""
from copy import deepcopy

SERVICE_REASON='Invalid current switch authority in geometry cache request'

def rebind_projection(search,original,projected,cut_authority):
    """Validate the original edge and calculate its projected metadata hash.

    The original terminal proof is deliberately NOT updated here. The existing
    actual-frontier check must still refresh the exact terminal context before
    any incident native producer can consume the new clock or switch.
    """
    previous={(e['from'],e['to']):e for e in original['edges']}
    for edge in projected['edges']:
        if edge.get('transition_policy')!='native_switch':continue
        pair=(edge['from'],edge['to']);old=previous[pair]
        if not old.get('finite_terminal_switch') or old.get('native_switch_authority_sha256')!=cut_authority(*pair,old):
            from superdj_rebuild.errors import ServiceBlocked
            raise ServiceBlocked('Invalid original switch metadata before source projection; no musical refusal',producer_started=False)
        if old['cue_locks']==edge['cue_locks']:continue
        if not old.get('finite_placeholder') and search._book(pair).state.get('accepted') is not None:
            raise ValueError('Projected source loop would change a previously accepted native switch boundary')
        if not old.get('finite_placeholder'):
            search.note('prospective_terminal_geometry_rebound',pair=list(pair),old_cues=old['cue_locks'],projected_cues=edge['cue_locks'],terminal_proof_not_updated=True,physical_cut_not_authorized=True)
        edge['native_switch_authority_sha256']=cut_authority(*pair,edge)

def service_only_steps(book):
    return {k:deepcopy(v)for k,v in book.state['steps'].items()
         if v.get('disposition')=='precheck_skipped' and v.get('audio_attempts')==0
         and v.get('evidence',{}).get('kind')=='exact_geometry'
         and v.get('evidence',{}).get('reason')==SERVICE_REASON}

def reopen_service_only(book):
    """Correct only the misclassified zero-audio administrative skips.

    Do not reset an accepted or in-flight ticket or any genuine acoustic
    refusal. Keep every original proof in the append-only journal.
    """
    if book.state.get('accepted') is not None or book.state.get('active') is not None:return []
    old=service_only_steps(book)
    if not old:return []
    for key in old:del book.state['steps'][key]
    book.event('service_metadata_refusals_superseded',previous_steps=old,reason='Prospective loop CUE changed an unaccepted neighbouring switch geometry hash; corrected metadata projection',physical_attempts_reset=False,acoustic_refusals_reset=False)
    return [int(k)for k in old]
