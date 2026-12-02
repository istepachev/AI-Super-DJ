"""Keep pair-dependent early refusals separate from native audio identities.

The physical signature binds the incoming source bytes and native clock. The
outgoing measured audit is an additional dependency of the optimistic pair
gate, not an input to native PCM production. Never cache a successful gate.
"""
from collections import OrderedDict, Counter
from copy import deepcopy
from transition_telemetry import digest
from native_store import plain
from superdj.execution import key_for


def context(producer, deps, sig):
    edge=deps.get('previous') or {}
    if edge.get('tempo_technique')!='shared_phase_sync' or not sig:
        return None
    if getattr(producer,'__qualname__','')!='render_plan.<locals>.render_one.<locals>.<lambda>':
        return None
    cells=dict(zip(producer.__code__.co_freevars,producer.__closure__ or ()))
    if not {'clips','position','identity','prepare_clip'}<=cells.keys():
        return None
    clips=cells['clips'].cell_contents;pos=cells['position'].cell_contents
    if not isinstance(pos,int) or pos<1 or len(clips)<pos:return None
    clip=clips[pos-1];identity=cells['identity'].cell_contents
    if clip.get('id')!=edge.get('from') or identity!=edge.get('to') or identity!=deps['record']['id']:
        return None
    warp=clip.get('warp') or {}
    # These are exactly the two outgoing observations read by the pinned
    # validate_overlap_attacks/reliability. Use both full observation maps.
    audit=(warp.get('post_render_transient_audit') or {}).get('final')
    alignment=(warp.get('source_kick_alignment') or {}).get('tail')
    if not isinstance(audit,dict) or not isinstance(alignment,dict):return None
    return key_for(plain({'contract':'exact_pair_ceiling_v1','incoming_physical_signature':sig,
                         'edge':{k:edge[k] for k in ('from','to','beats','tempo_technique')},
                         'outgoing_final_audit':audit,'outgoing_tail_alignment':alignment}))


def is_exact_refusal(e):
    return (e.get('stage')=='prestretch_pair_ceiling' and e.get('stretch_not_started') is True
            and e.get('timing_gate_relaxed') is False and e.get('native_failure_cache_allowed') is False
            and (e.get('pair_ceiling') or {}).get('reject') is True)


class Memo:
    def __init__(self):self.entries=OrderedDict();self.metrics=Counter()
    def get(self,key):
        if key and key in self.entries:
            self.entries.move_to_end(key);self.metrics['avoided_pair_preflight']+=1
            return deepcopy(self.entries[key])
        return None
    def remember(self,key,error):
        if key and is_exact_refusal(error.evidence):
            self.entries[key]=(error.outgoing,error.incoming,error.reason,deepcopy(plain(error.evidence)))
            self.metrics['exact_refusals_observed']+=1
            if len(self.entries)>4096:self.entries.popitem(last=False)
    def context_for_telemetry(self,journal,original_context,variant,search,identity,key):
        """Only disambiguate an observed pre-stretch *pair* refusal collision.

        An actual native attempt or an unknown collision still reaches the
        original duplicate guard. The new identity is a distinct ladder slot,
        never a second physical attempt for a consumed variant.
        """
        if not identity:return original_context
        old=digest(dict(build=journal.build_id,context=original_context,variant=variant))
        if old not in journal.active:return original_context
        if old not in journal.closed:return original_context
        terminal=next((e for e in reversed(journal.events) if e.get('event')=='attempt_finished' and e.get('attempt_id')==old),None)
        evidence=(terminal or {}).get('local_evidence',{}).get('original_evidence',{})
        if not terminal or terminal['actual_executed'] or terminal['outcome']!='input_ineligible' or not is_exact_refusal(evidence):return original_context
        order=search.current_plan['order'];at=order.index(identity)
        if not at:return original_context
        pair=(order[at-1],identity);node=search.selected[pair];state=search._book(pair).state
        rank=node['rank']
        if state.get('accepted') is not None or state.get('active') is not None or str(rank) in state['steps']:
            return original_context
        self.metrics['pair_telemetry_collisions_reconciled']+=1
        return digest({'original_native_context':original_context,'pair':list(pair),'ladder_rank':rank,
                       'ladder_variant':node['variant_id'],'outgoing_measurement_binding':key})
