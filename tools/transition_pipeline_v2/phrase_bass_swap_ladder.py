"""Fresh-ladder binding for the separate phrase bass swap; never edits a live ledger.

Only a renderer that dispatches this route before the ordinary paired
unrouted-attack prerequisite may enable the new nodes. Legacy routes retain
their original prerequisite and all original final quality gates.
"""
from __future__ import annotations

import copy
import hashlib
import json

try:
    from .phrase_bass_swap import (METHOD,CONTRACT_VERSION,MINIMUM_BEATS,PhraseProof,UnqualifiedSwap,
        choose_phrase_boundary,full_deck_timing,prepare_stem_packet,render_candidate,validate_final_binding)
except ImportError:
    from phrase_bass_swap import (METHOD,CONTRACT_VERSION,MINIMUM_BEATS,PhraseProof,UnqualifiedSwap,
        choose_phrase_boundary,full_deck_timing,prepare_stem_packet,render_candidate,validate_final_binding)


def _variant(bars):
    key={'method':METHOD,'contract_version':CONTRACT_VERSION,'bars':bars}
    variant_id=hashlib.sha256(json.dumps(key,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return {'id':'M_PHRASE_BASS_SWAP','name':'Phrase-boundary exclusive bass and percussion swap',
        'method':METHOD,'bars':bars,'variant_id':variant_id,'contract_version':CONTRACT_VERSION,
        'maximum_attempts':1,'automatic_allowed':True,'runtime_binding_qualified':False,
        'status':'isolated_candidate','actual_audio_status':'requires_real_route_qualification',
        'tier':'ordinary_then_conditional_smooth','attempts':[{'slot':1,'cue_preference':'verified_verse_chorus_downbeat','state':'one_preflight_required'}],
        'description':'Long original upper-band blend. Outgoing bass and estimated drums exclusively own the rhythm until a verified verse/chorus downbeat; incoming then takes ownership without simultaneous low/drum gain.',
        'requirements':'Verified actual source CUE with section direction, source identity and selected clock; independent final deck timing and source observability; exact aligned stems; original actual blended 3 ms, coverage, energy and voice gates.',
        'preflight_checks':['source_binding','native_CUE_meter','verified_verse_chorus_downbeat','window_capacity',
            'protected_material','playback_budget','exact_previous_refusal','musical_tempo_limits',
            'independent_native_local_timing','owned_bass_support','local_spectral_competition','estimated_voice_competition','gain_geometry'],
        'ordinary_unrouted_paired_attack_prerequisite':False,'ordinary_simultaneous_bass_collision_prerequisite':False,
        'actual_audible_paired_attack_gate':True}


def extend_fresh_catalogue(nodes, *, fresh_build, dispatchers, qualified=False):
    """Return a newly ranked copy; never mutate saved slots or original nodes.

    A route family is added once per existing eligible long overlap length,
    immediately after `sync_legacy` for that length (preserving every existing
    relative rank). Native switch remains terminal. Callers must configure a
    separate fresh catalogue digest before creating any pair ledger.

    `qualified=True` is a caller-owned deployment decision only after the
    integrated runtime and real music have been verified. Without it the
    catalogue exposes the isolated route but must not dispatch it automatically.
    """
    if not fresh_build:raise ValueError('Cannot alter an existing ladder catalogue or consumed slots')
    if dispatchers.get(METHOD) is not dispatch_candidate:
        raise ValueError('Missing explicit phrase bass swap dispatch before shared unrouted attack prerequisite')
    if any(node.get('method')==METHOD for node in nodes):raise ValueError('Phrase bass swap already exists')
    existing=copy.deepcopy(list(nodes));result=[];added=set()
    if not existing or existing[-1].get('method')!='native_switch':raise ValueError('Expected terminal native switch')
    for node in existing:
        result.append(node);bars=node.get('bars')
        if (node.get('method')=='sync_legacy' and type(bars)is int and bars*4>=MINIMUM_BEATS
                and node.get('automatic_allowed') and bars not in added):
            extra=_variant(bars);added.add(bars)
            extra['automatic_allowed']=bool(qualified)
            extra['runtime_binding_qualified']=bool(qualified)
            result.append(extra)
    if not added:raise ValueError('No long shared-clock overlap stages; no silent catalogue extension')
    for rank,node in enumerate(result,1):node['rank']=rank
    return result


def preflight(node, *, proof, clock, warps, binding, overlap_frames, sample_rate):
    """Cheap candidate-specific proof; advisory UNKNOWN is not acoustic REFUSED."""
    if node.get('method')!=METHOD or node.get('contract_version')!=CONTRACT_VERSION:
        raise ValueError('Wrong phrase bass swap contract')
    if type(node.get('bars'))is not int or node['bars']*4<MINIMUM_BEATS:
        return {'status':'REJECT','proof':'reported stage length is below the mandatory eight-bar route contract'}
    if not isinstance(clock,dict) or clock.get('beats')!=node['bars']*4:
        return {'status':'UNKNOWN','reason':'Missing or inconsistent selected shared-clock geometry'}
    if not isinstance(proof,PhraseProof):
        return {'status':'UNKNOWN','reason':'Need actual verified verse/chorus downbeat CUE; estimated structural cues are not proof'}
    try:boundary=choose_phrase_boundary(proof,clock,warps,binding,n=overlap_frames,sample_rate=sample_rate)
    except UnqualifiedSwap as exc:return {'status':'UNKNOWN','reason':str(exc)}
    return {'status':'PASS','scope':'selected phrase and geometry only; not acoustic success','boundary':boundary}


def dispatch_candidate(node, outgoing, incoming, sample_rate, *, clock, phase, warps, binding,
                       proof, directory, stem_packet=None, style='zhilin', profile=None, ffmpeg='ffmpeg'):
    """Dedicated one-attempt dispatch with independent gate before stem work.

    Do not invoke ordinary pre-routed pair coincidence or assume that a zero
    drum fader silences the entire source. Missing evidence propagates as
    UnqualifiedSwap; service errors propagate unchanged. Only the coordinator
    may commit the actual attempt or record a verified musical refusal.
    """
    preliminary=preflight(node,proof=proof,clock=clock,warps=warps,binding=binding,
        overlap_frames=len(outgoing),sample_rate=sample_rate)
    if preliminary['status']!='PASS':
        raise UnqualifiedSwap(preliminary.get('reason',preliminary.get('proof')))
    validate_final_binding(outgoing,incoming,sample_rate,warps,binding)
    full_deck_timing(warps,clock,n=len(outgoing),sample_rate=sample_rate)
    if stem_packet is None:stem_packet=prepare_stem_packet(outgoing,incoming,sample_rate,directory,ffmpeg=ffmpeg)
    return render_candidate(outgoing,incoming,sample_rate,clock=clock,phase=phase,warps=warps,
        binding=binding,proof=proof,stem_packet=stem_packet,directory=directory,style=style,profile=profile,ffmpeg=ffmpeg)


def main():
    """Read-only command-line preview of the fresh catalogue extension."""
    from argparse import ArgumentParser
    from pathlib import Path
    parser=ArgumentParser(description='Show optional phrase-swap stages without producing audio or changing a live catalogue')
    parser.add_argument('catalogue',type=Path)
    args=parser.parse_args()
    old=json.loads(args.catalogue.read_text(encoding='utf-8'))['variants']
    extended=extend_fresh_catalogue(old,fresh_build=True,dispatchers={METHOD:dispatch_candidate})
    assert [n['variant_id'] for n in old]==[n['variant_id'] for n in extended if n['method']!=METHOD]
    print(json.dumps({'original_variants':len(old),'preview_variants':len(extended),
        'old_relative_order_preserved':True,'terminal_method':extended[-1]['method'],
        'new_variants':[{k:n[k] for k in ('rank','bars','method','automatic_allowed','variant_id')} for n in extended if n['method']==METHOD]},
        ensure_ascii=False,indent=2))


if __name__=='__main__':main()
