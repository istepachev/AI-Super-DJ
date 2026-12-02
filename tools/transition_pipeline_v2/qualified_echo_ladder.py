"""Fresh-only catalogue and exact eight-bar echo qualification dispatcher."""
from __future__ import annotations

import copy
import json
import hashlib
from pathlib import Path
import numpy as np

try:
    from . import qualified_echo_recipes as q
    from .phrase_bass_swap import pcm_sha256,validate_final_binding,UnqualifiedSwap
except ImportError:
    import qualified_echo_recipes as q
    from phrase_bass_swap import pcm_sha256,validate_final_binding,UnqualifiedSwap


REVIEWED_SAMPLE_RATE=48000


class UnqualifiedEcho(ValueError):
    """Required actual prepared evidence or recognition is absent; not PASS."""


class EchoRefused(ValueError):
    """An executed acoustic gate measured a violation."""


DESCRIPTIONS={q.FREQUENCY:'Filtered high-middle, finite six-tap echo on unchanged dry mix',
    q.LOOP:'Native sixteen-beat upper percussion loop repeated twice and finite frequency echo on unchanged dry mix',
    q.VOCAL:'Complementary foreground voice exit and entry and finite outgoing vocal echo'}


def _variant(method):
    if method not in q.METHODS:raise ValueError('Unknown reviewed echo method')
    payload={'method':method,'bars':q.BARS,'recipe_version':q.CONTRACT_VERSION}
    variant_id=hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return {'id':'M_'+method.upper(),'name':DESCRIPTIONS[method],'method':method,'bars':q.BARS,
        'variant_id':variant_id,'recipe_version':q.CONTRACT_VERSION,'maximum_attempts':1,
        'automatic_allowed':False,'runtime_binding_qualified':False,'status':'real_positive_controls_passed_portable_candidate',
        'actual_audio_status':'verified_on_separate_real_music_positive_control_not_on_all_pairs',
        'tier':'native_or_experimental_effect_then_switch','description':DESCRIPTIONS[method],
        'attempts':[{'slot':1,'cue_preference':'best_supported_by_saved_features','state':'one_preflight_required'}],
        'preflight_checks':['source_binding','native_CUE_meter','window_capacity','protected_material','playback_budget',
            'exact_previous_refusal','musical_tempo_limits','native_local_timing','paired_attack_prerequisite',
            'legacy_Zhilin_gain_geometry','local_harmony','local_spectral_competition','aligned_vocal_estimates']+
            (['native_percussion_loop_packet','native_loop_seam_and_clock'] if method==q.LOOP else [])}


def extend_fresh_echo_catalogue(nodes, *, fresh_build, dispatchers, qualified_methods=()):
    """Add exactly three slots next to last; old rank ordering is unchanged.

    The three reviewed recipes passed separate real controls, but automatic
    enablement additionally needs an integrated new runtime dispatch check.
    No historical or active ledgers are touched here.
    """
    if not fresh_build:raise ValueError('Cannot add effects to a saved ladder or its consumed slots')
    qualified=set(qualified_methods)
    if not qualified.issubset(q.METHODS):raise ValueError('Unexpected qualification key')
    if any(dispatchers.get(method) is not dispatch_candidate for method in q.METHODS):
        raise ValueError('All three distinct methods need explicit one-slot dispatch')
    result=copy.deepcopy(list(nodes))
    if not result or result[-1].get('method')!='native_switch' or any(n.get('method') in q.METHODS for n in result):
        raise ValueError('Expected unchanged terminal native switch and no duplicate effect variants')
    additions=[]
    for method in q.METHODS:
        node=_variant(method);node['automatic_allowed']=method in qualified;node['runtime_binding_qualified']=method in qualified
        additions.append(node)
    result[-1:-1]=additions
    for rank,node in enumerate(result,1):node['rank']=rank
    return result


def extend_fresh_effect_catalogue(nodes, *, fresh_build, dispatchers, qualified_methods=(), qualified_phrase_swap=False):
    """Convenience wrapper: six long phrase swap stages plus three echo slots."""
    try:from .phrase_bass_swap_ladder import extend_fresh_catalogue
    except ImportError:from phrase_bass_swap_ladder import extend_fresh_catalogue
    with_swap=extend_fresh_catalogue(nodes,fresh_build=fresh_build,dispatchers=dispatchers,qualified=qualified_phrase_swap)
    return extend_fresh_echo_catalogue(with_swap,fresh_build=fresh_build,dispatchers=dispatchers,qualified_methods=qualified_methods)


def preflight(node, *, transition, sample_rate, has_voices, has_loop_packet):
    method=node.get('method')
    if method not in q.METHODS or node.get('recipe_version')!=q.CONTRACT_VERSION:raise ValueError('Wrong echo recipe contract')
    if node.get('bars')!=q.BARS:return {'status':'REJECT','proof':'Only the eight-bar form of this reviewed effect is qualified'}
    clock=transition.get('shared_clock') or {}
    # Missing evidence is not a proven acoustic failure. Do not mark the
    # agreed 32-beat route unavailable due to other candidate geometry.
    if (sample_rate!=REVIEWED_SAMPLE_RATE or transition.get('tempo_technique')!='shared_phase_sync'
            or clock.get('beats')!=q.BEATS or transition.get('finite_recipe_actual_mid_mode')!='legacy'
            or transition.get('percussion_estimates') or (transition.get('vocal_processing') or {}).get('executed')
            or (transition.get('frequency_processing') or {}).get('bass_hz')!=180.):
        return {'status':'UNKNOWN','reason':'Need original reviewed exact 48 kHz, thirty-two-beat timed dry Zhilin legacy route with no other percussion or foreground effect'}
    if not has_voices:return {'status':'UNKNOWN','reason':'Both actual aligned vocal estimates required by unchanged voice test'}
    if method==q.LOOP and not has_loop_packet:return {'status':'UNKNOWN','reason':'Need exact native prepared percussion and physical loop coordinates; no normalized-grid substitute'}
    return {'status':'PASS','scope':'structural prerequisites only; all actual acoustic tests still required'}


def _audio(arrays):
    A,B,va,vb=[np.asarray(x,dtype=np.float32) for x in arrays]
    if (A.ndim!=2 or A.shape[1]!=2 or not len(A) or any(v.shape!=A.shape or not np.isfinite(v).all() for v in (A,B,va,vb))):
        raise UnqualifiedEcho('Exact aligned stereo decks and both voice estimates must have identical PCM geometry')
    return A,B,va,vb


def _validate_loop(packet, clip, source_binding, sample_rate):
    if not packet:raise UnqualifiedEcho('Missing native percussion loop packet')
    source=np.asarray(packet.get('source'),dtype=np.float32)
    if source.ndim!=2 or source.shape[1]!=2 or not np.isfinite(source).all():raise UnqualifiedEcho('Invalid native percussion source shape')
    if (packet.get('source_pcm_sha256')!=pcm_sha256(source,sample_rate)
            or not source_binding.get('prepared_drum_sha256') or packet.get('prepared_drum_sha256')!=source_binding['prepared_drum_sha256']
            or packet.get('source_track_id')!=clip['id'] or packet.get('sample_rate')!=sample_rate):
        raise UnqualifiedEcho('Native percussion packet not bound to exact selected prepared track')
    warp=clip['warp'];mapping=warp['input_output_beat_mapping']['tail'];events={int(e['beat']):e for e in warp['source_kick_alignment']['tail']['events']}
    sx=[round(float(p['source_seconds'])*sample_rate) for p in mapping[:17]]
    for j in range(1,16):
        if j in events:sx[j]=round(events[j]['source_seconds']*sample_rate)
    if (len(sx)!=17 or list(packet.get('source_frames',[]))!=sx or set(packet.get('known_beats',[]))!=set(events)
            or type(packet.get('source_origin_frame'))is not int):
        raise UnqualifiedEcho('Loop points differ from actual native mapped/observed source coordinates')
    return {**packet,'source':source}


def _require_admitted_session(directory):
    from superdj.execution import current
    from superdj.storage_budget import validate_storage_path
    if current() is None:raise RuntimeError('Echo final acoustic verification requires the existing admitted renderer session')
    validate_storage_path(directory)


def dispatch_candidate(node, outgoing, incoming, sample_rate, *, phase, gains, clips, transition,
                       binding, vocal_out, vocal_in, loop_packet=None, approved_dry=None,
                       directory, ffmpeg='ffmpeg',on_waveform=None):
    """Run the reviewed echo effect on exact previously timed dry geometry.

    Does not generate timing, choose a different CUE, rerender source arrays,
    create a new session, retry the effect, or touch an existing ledger. The
    original renderer's admitted session is required for the original acoustic
    analyzer's possible model fallback. Every returned report includes actual
    executed final gates and the exact one variant's input/processing identity.
    """
    from superdj import mixing,transition_quality as quality
    from superdj.kick_grid import validate_overlap_attacks
    from superdj.percussion import verification_components,verify_blended_fronts
    from superdj.difficult_mix import audit_impulse
    preliminary=preflight(node,transition=transition,sample_rate=sample_rate,has_voices=vocal_out is not None and vocal_in is not None,has_loop_packet=loop_packet is not None)
    if preliminary['status']!='PASS':raise UnqualifiedEcho(preliminary.get('reason',preliminary.get('proof')))
    _require_admitted_session(directory)
    A,B,va,vb=_audio((outgoing,incoming,vocal_out,vocal_in));n=len(A);clock=transition['shared_clock'];method=node['method']
    if len(clips)!=2 or clips[0]['id']!=transition.get('from') or clips[1]['id']!=transition.get('to'):
        raise UnqualifiedEcho('Exact selected timed clips do not match transition IDs')
    warps={role:clip['warp'] for role,clip in zip(('tail','head'),clips)}
    try:validate_final_binding(A,B,sample_rate,warps,binding)
    except UnqualifiedSwap as exc:raise UnqualifiedEcho(str(exc)) from exc
    for role,clip,voice in zip(('tail','head'),clips,(va,vb)):
        if (binding.get(role,{}).get('id')!=clip['id'] or binding[role].get('voice_pcm_sha256')!=pcm_sha256(voice,sample_rate)
                or not binding[role].get('voice_provenance')):
            raise UnqualifiedEcho('Missing or mismatched aligned voice evidence')
    frames=np.asarray(clock.get('beat_output_frames',[]));phase=np.asarray(phase,dtype=float)
    if (clock.get('frames')!=n or frames.shape!=(q.BEATS+1,) or frames[0]!=0 or frames[-1]!=n
            or np.any(np.diff(frames)<=0) or np.any(frames!=np.rint(frames)) or phase.shape!=(n,)):
        raise UnqualifiedEcho('Missing exact integer shared beat clock')
    expected_phase=np.interp(np.arange(n),clock['output_frames'],clock['phase'])/clock['beats'];expected_phase[-1]=1.
    if not np.array_equal(phase,expected_phase):raise UnqualifiedEcho('Effect phase differs from actual shared integrated clock')
    expected,_=mixing.recorded_envelopes(n,q.BEATS,transition,style='zhilin',beat_phase=phase)
    if set(gains)!=set(expected) or any(not np.array_equal(gains[k],expected[k]) for k in expected):raise UnqualifiedEcho('Actual dry gains differ from reviewed original envelope reconstruction')
    del expected,expected_phase
    if method==q.LOOP:loop_packet=_validate_loop(loop_packet,clips[0],binding['tail'],sample_rate)
    # Do not send an effect to final rendering when either original dry deck
    # misses the shared beat grid. Existing full-deck pair gate is unchanged.
    try:paired=validate_overlap_attacks(clips,[copy.deepcopy(transition)])
    except ValueError as exc:
        evidence=getattr(exc,'evidence',{})
        if evidence.get('paired_attack_audit') or 'an individual rendered attack misses the shared clock' in str(exc):
            error=EchoRefused(str(exc));error.evidence=evidence;raise error from exc
        if any(reason in str(exc) for reason in ('no adequate shared acoustic attack evidence',
                'native initial fronts remain unverified','source bass attacks remain unverified','recovered bass signatures remain unverified')):
            raise UnqualifiedEcho(str(exc)) from exc
        raise
    if len(paired)!=1:raise UnqualifiedEcho('Original full-deck paired attack gate did not execute')
    continuity=mixing.validate_handoff_continuity(gains,phase,q.BEATS,style='zhilin')
    if approved_dry is not None:
        dry=verification_components(A,B,sample_rate,gains,bass_hz=180.)
        if np.asarray(approved_dry).shape!=A.shape or not np.isfinite(approved_dry).all():raise UnqualifiedEcho('Retained dry witness belongs to other geometry')
        dry_difference=float(np.max(abs(dry['tail']+dry['head']-approved_dry)));del dry
        if dry_difference>2e-6:raise UnqualifiedEcho('Prior dry witness was not exactly reconstructed')
    else:dry_difference=None
    actual=q.recipe(method,A,B,va,vb,sample_rate,phase=phase,clock=clock,gains=gains,loop_packet=loop_packet)
    if on_waveform is not None:on_waveform()
    mixed=actual['mixed'];wet=actual['wet'];components=actual['components'];wet_peak=float(np.max(abs(wet)))
    if wet_peak<=1e-5:raise EchoRefused('Actual wet effect is below the reviewed audible effect floor')
    endpoint_error=float(max(np.max(abs(mixed[0]-A[0])),np.max(abs(mixed[-1]-B[-1]))))
    if endpoint_error>2e-6:raise EchoRefused('Echo effect changed an original dry endpoint')
    report={'method':method,'variant_id':node['variant_id'],'paired':paired,'continuity':continuity,
        'energy':quality.audit_energy(A,B,mixed,sample_rate),'impulse':audit_impulse(A,B,mixed,sample_rate),
        'local':quality.local_reliability(clips,transition,A,B,sample_rate,style='zhilin',beat_phase=phase),
        'coverage':quality.reliability(clips,transition),
        'voice':q.audit_actual_routed_vocals(mixed,actual['out_voice'],actual['in_voice'],sample_rate),
        'wet_peak':wet_peak,'wet_rms':float(np.sqrt(np.mean(wet**2))),'endpoint_max_error':endpoint_error,
        'old_dry_max_difference':dry_difference,'wet_as_possible_voice_conservative':actual['wet_as_possible_voice_conservative']}
    if actual['loop_proof'] is not None:report['loop']=actual['loop_proof']
    # Measure original stock final combined fronts, even when a cheap gate
    # already failed; record both actual outcomes rather than mislabeling them.
    try:checked,front=verify_blended_fronts(mixed,sample_rate,warps['tail'],warps['head'],gains,directory,
        ffmpeg=ffmpeg,components=components,allow_pitch_changing_residual=False)
    except ValueError as exc:
        evidence=getattr(exc,'evidence',{})
        if evidence.get('stage') in ('actual combined individual percussion front','actual combined paired percussion fronts'):
            error=EchoRefused(str(exc));error.evidence={**report,'combined_front':{'passed':False,'evidence':evidence}};raise error from exc
        if str(exc) in ('Combined percussion fronts remain unverified; review the source window',
                'Known native initial fronts remain unverified in the actual blend; review the source window',
                'Recovered bass attacks remain unverified in the actual blend; review the source window'):
            raise UnqualifiedEcho(str(exc)) from exc
        raise
    if not np.array_equal(checked,mixed) or front.get('local_combined_waveform_refinements'):
        raise RuntimeError('Unexpected change of actual echo PCM during verification')
    report['combined_front']={'passed':bool(front.get('executed')),'result':front}
    if not report['combined_front']['passed'] or front.get('measurement_limit_seconds')!=.003:
        raise UnqualifiedEcho('Actual combined echo front recognition did not execute at original 3 ms tolerance')
    report['passed']=all(report[key]['passed'] for key in ('continuity','energy','impulse','local','coverage','voice','combined_front'))
    if not report['passed']:
        error=EchoRefused('Actual reviewed echo failed one or more original final quality gates');error.evidence=report;raise error
    return mixed,report


def main():
    """Read-only preview of all extra effect stages; no rendering or writes."""
    from argparse import ArgumentParser
    try:from . import phrase_bass_swap_ladder as swap
    except ImportError:import phrase_bass_swap_ladder as swap
    parser=ArgumentParser(description='Preview additional phrase swap and reviewed echo routes for a fresh catalogue')
    parser.add_argument('catalogue',type=Path);args=parser.parse_args()
    old=json.loads(args.catalogue.read_text(encoding='utf-8'))['variants'];registered={m:dispatch_candidate for m in q.METHODS};registered[swap.METHOD]=swap.dispatch_candidate
    new=extend_fresh_effect_catalogue(old,fresh_build=True,dispatchers=registered)
    assert [n['variant_id'] for n in old]==[n['variant_id'] for n in new if n['method'] not in {*q.METHODS,swap.METHOD}]
    print(json.dumps({'original_variants':len(old),'preview_variants':len(new),'terminal_method':new[-1]['method'],
        'additional_routes':[{k:n[k] for k in ('method','bars','rank','automatic_allowed')} for n in new if n['method'] in {*q.METHODS,swap.METHOD}]},indent=2))


if __name__=='__main__':main()
