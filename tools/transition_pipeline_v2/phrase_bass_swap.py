"""Explicit verse/chorus bass-and-percussion swap on a long shared clock.

This is deliberately *not* an override of the ordinary continuity or paired
attack gates.  It has a distinct routing contract: two independent decks do
not share the low band or estimated percussion at any output sample. Upper
accompaniment continues the ordinary long DJ Zhilin handoff. Audible residual
source signatures are still subject to the stock actual-blend identity and
3 ms timing checks. Missing evidence is not a musical failure or success.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, asdict
from typing import Mapping

import numpy as np


METHOD = 'phrase_bass_swap'
CONTRACT_VERSION = 1
TOLERANCE_SECONDS = .003
FADE_SECONDS = .005
MINIMUM_BEATS = 32


class UnqualifiedSwap(ValueError):
    """Insufficient evidence; do not record as a proven musical refusal."""


class SwapRefused(ValueError):
    """A measured violation of this candidate's own audio contract."""


@dataclass(frozen=True)
class PhraseProof:
    role: str                         # tail or head
    track_id: str
    source_sha256: str
    source_frame: int                # in the same prepared source clock
    source_sample_rate: int
    before: str                      # verse or chorus
    after: str
    evidence_id: str                 # reviewed structural index record ID
    musical_phrase_verified: bool
    grid_anchor: str
    provenance: str                  # e.g. reviewed sections of real source


def pcm_sha256(pcm, sample_rate):
    """Same final deck PCM key as final_drum_estimates."""
    return hashlib.sha256(str(sample_rate).encode()+np.asarray(pcm,dtype='float32').tobytes()).hexdigest()


def warp_evidence_sha256(warp, role):
    """Bind the exact selected role's saved native references and measured audit."""
    evidence={'map':warp['input_output_beat_mapping'][role],
        'source':warp['source_kick_alignment'][role],
        'audit':warp['post_render_transient_audit']['final']}
    return hashlib.sha256(json.dumps(evidence,sort_keys=True,separators=(',',':'),allow_nan=False,
        default=lambda v:v.item() if isinstance(v,np.generic) else str(v)).encode()).hexdigest()


def validate_final_binding(outgoing, incoming, sample_rate, warps, binding):
    """Adapter must bind saved verified warp evidence to the exact crop PCM.

    This is an identity check, not regeneration of the final acoustic audit.
    Caller obtains binding only at the normal prepared-clip audit boundary.
    """
    for role,pcm in (('tail',outgoing),('head',incoming)):
        row=binding.get(role,{})
        try:warp_hash=warp_evidence_sha256(warps.get(role,{}),role)
        except (KeyError,ValueError,TypeError) as exc:raise UnqualifiedSwap('Missing bound measured warp evidence') from exc
        if row.get('final_overlap_pcm_sha256')!=pcm_sha256(pcm,sample_rate) or row.get('warp_evidence_sha256')!=warp_hash:
            raise UnqualifiedSwap('Saved timing evidence does not bind both selected final overlap PCM and native reference audit')


def _clock(clock, n):
    if not isinstance(clock,Mapping):raise UnqualifiedSwap('Missing actual shared clock')
    count=clock.get('beats')
    frames=np.asarray(clock.get('beat_output_frames',[]),dtype=float)
    if (isinstance(count,bool) or not isinstance(count,(int,np.integer)) or count<MINIMUM_BEATS
            or frames.shape!=(count+1,) or not np.isfinite(frames).all() or frames[0]!=0
            or np.any(np.diff(frames)<=0) or np.max(abs(frames-np.rint(frames)))>1e-8
            or abs(frames[-1]-n)>1):
        raise UnqualifiedSwap('Requires a real common sample-frame clock with at least eight bars')
    return int(count),frames.astype(np.int64)


def choose_phrase_boundary(proof: PhraseProof, clock, warps: Mapping, binding: Mapping, *, n, sample_rate):
    """Use an independently reviewed native phrase CUE mapped by the exact decks.

    `binding` identifies the actual selected decks, source hashes and clock of
    their native analysis. No phrase label is manufactured from beat counting,
    generic section cues, loudness change, or approximate BPM.
    """
    count,frames=_clock(clock,n)
    if (not isinstance(proof,PhraseProof) or proof.role not in ('tail','head')
            or proof.musical_phrase_verified is not True or proof.grid_anchor!='downbeat'
            or {proof.before,proof.after}!={'verse','chorus'} or not proof.evidence_id
            or not proof.provenance or type(proof.source_frame)is not int or proof.source_frame<0
            or type(proof.source_sample_rate)is not int or proof.source_sample_rate<=0):
        raise UnqualifiedSwap('Missing reviewed verse-to-chorus or chorus-to-verse downbeat evidence')
    deck=binding.get(proof.role,{})
    if (deck.get('id')!=proof.track_id or deck.get('source_sha256')!=proof.source_sha256
            or len(proof.source_sha256)!=64 or deck.get('source_sample_rate')!=proof.source_sample_rate):
        raise UnqualifiedSwap('Phrase CUE does not bind the actual selected source and analysis clock')
    mapping=(warps.get(proof.role) or {}).get('input_output_beat_mapping',{}).get(proof.role,[])
    if len(mapping)!=count+1:
        raise UnqualifiedSwap('Phrase CUE needs the exact final deck clock map')
    try:
        inputs=np.array([v['source_seconds'] for v in mapping],dtype=float)
        outputs=np.array([v['output_seconds'] for v in mapping],dtype=float)
        beat_ids=[v['beat'] for v in mapping]
    except (KeyError,TypeError,ValueError) as error:
        raise UnqualifiedSwap('Incomplete final deck clock map') from error
    if (beat_ids!=list(range(count+1)) or not np.isfinite(inputs).all() or not np.isfinite(outputs).all()
            or np.any(np.diff(inputs)<=0) or np.any(np.diff(outputs)<=0)
            or not np.all(abs((outputs-outputs[0])*sample_rate-frames)<=.500001)):
        raise UnqualifiedSwap('Selected deck mapping disagrees with the common integer output frames')
    # Verified native CUE is the actual selected source beat, not a nearest
    # musical square guessed from the mixed clip. Match within one source sample.
    matches=np.flatnonzero(abs(inputs*proof.source_sample_rate-proof.source_frame)<=.500001)
    if len(matches)!=1:
        raise UnqualifiedSwap('Reviewed native phrase CUE is not present exactly in the selected deck')
    beat=int(matches[0]);frame=int(frames[beat])
    if beat%4 or not 9<=beat<=count-8:
        raise UnqualifiedSwap('Phrase CUE must be an interior bar downbeat with at least eight beats for each owner')
    return {'beat':beat,'output_frame':frame,'output_seconds':frame/sample_rate,
        'source_proof':asdict(proof),'verified_source_coordinate':True}


def phrase_gains(n, sample_rate, clock, phase, boundary, *, style='zhilin', profile=None):
    """Ordinary long mids/highs + click-safe break-before-make low/drum faders."""
    from superdj.mixing import envelopes, smooth, validate_handoff_continuity
    count,frames=_clock(clock,n)
    beat=boundary['beat'];frame=boundary['output_frame']
    if type(beat)is not int or beat%4 or not 9<=beat<=count-8 or frame!=frames[beat]:
        raise UnqualifiedSwap('Invalid or displaced phrase downbeat')
    phase=np.asarray(phase,dtype=float)
    if phase.shape!=(n,) or not np.all(np.isfinite(phase)):
        raise UnqualifiedSwap('Missing actual rendered beat phase')
    # The short zero-overlap faders finish before even an earliest permitted
    # incoming attack. They begin long after the previous beat; never cut it.
    fade=max(2,round(FADE_SECONDS*sample_rate));guard=int(np.ceil(TOLERANCE_SECONDS*sample_rate))
    quiet=frame-fade-guard;start=quiet-fade;end=quiet+fade
    if not frames[beat-1]+guard<start<quiet<end<=frame-guard or end>=n:
        raise UnqualifiedSwap('Insufficient timing room around the verified downbeat')
    indices=np.minimum(frames[:-1],n-1)
    if np.max(abs(phase[indices]-np.arange(count)/count))>2e-4:
        raise UnqualifiedSwap('Beat-phase gain geometry is inconsistent with the actual common clock')
    ordinary,curves=envelopes(n,count,style=style,profile=profile,beat_phase=phase)
    baseline=validate_handoff_continuity(ordinary,phase,count,style=style)
    x=np.arange(n,dtype=float)
    old=(1-smooth((x-start)/fade))[:,None];new=smooth((x-quiet)/fade)[:,None]
    # Exactly one owner outside the predetermined short click guard. Never
    # obtain this curve by changing the stock continuity gate or a broad EQ.
    gains={**ordinary,'bass_out':old,'bass_in':new,'drums_out':old,'drums_in':new}
    if np.any(old*new) or np.max(old+new)>1 or old[0,0]!=1 or new[0,0]!=0 or old[-1,0]!=0 or new[-1,0]!=1:
        raise AssertionError('Bass swap ownership is not exclusive')
    if any(not np.array_equal(ordinary[key],gains[key]) for key in ('mid_out','mid_in','high_out','high_in')):
        raise AssertionError('The broad harmonic progression changed')
    return gains,{'method':METHOD,'contract_version':CONTRACT_VERSION,'start_frame':int(start),
        'zero_frame':int(quiet),'incoming_full_frame':int(end),'fade_frames_each':fade,'guard_frames':guard,
        'maximum_simultaneous_bass_gain_product':float(np.max(old*new)),
        'drum_ownership_identical_to_bass':True,'ordinary_mid_high_preserved':True,
        'ordinary_reference_curve':curves,'ordinary_reference_continuity':baseline,
        'ordinary_bass_continuity_applicable':False,
        'reason':'explicit phrase-boundary bass-and-drum exchange only, not a whole-spectrum switch'}


def routed_components(outgoing, incoming, sample_rate, gains, drums_out, drums_in):
    """Reconstruct both source contributions; estimated drums are not ground truth."""
    from superdj.percussion import verification_components
    arrays=[np.asarray(v) for v in (outgoing,incoming,drums_out,drums_in)]
    if (arrays[0].ndim!=2 or arrays[0].shape[1]!=2 or any(a.shape!=arrays[0].shape or not np.isfinite(a).all() for a in arrays)):
        raise UnqualifiedSwap('Requires both exact final stereo decks and both aligned estimated drum stems')
    components=verification_components(arrays[0],arrays[1],sample_rate,gains,drums_out=arrays[2],drums_in=arrays[3])
    return components['tail']+components['head'],components


def full_deck_timing(warps, clock, *, n, sample_rate):
    """Retain independent full-deck 3 ms and mandatory observability tests.

    No precondition of two simultaneous template matches: that assumption is
    for ordinary overlapping percussion. Independently measured grid errors
    on both decks are retained, and stock actual-blend paired checks still
    run whenever both signatures remain audible (including leakage).
    """
    from superdj.source_observability import required_bass_views
    from superdj.integrity import _timing_limit_exceeded
    count,frames=_clock(clock,n); reports={}
    for role in ('tail','head'):
        warp=warps.get(role) or {}; mapping=warp.get('input_output_beat_mapping',{}).get(role,[])
        if len(mapping)!=count+1:
            raise UnqualifiedSwap('Both exact final deck maps are mandatory')
        try:
            absolute=np.array([point['output_seconds'] for point in mapping],float)
            ids=[point['beat'] for point in mapping]
        except (KeyError,TypeError,ValueError) as error:
            raise UnqualifiedSwap('Final deck map is incomplete') from error
        if ids!=list(range(count+1)) or not np.all(np.isfinite(absolute)) or np.any(np.diff(absolute)<=0) or not np.all(abs((absolute-absolute[0])*sample_rate-frames)<=.500001):
            raise UnqualifiedSwap(f'{role} final map disagrees with shared output clock')
        source=warp.get('source_kick_alignment',{}).get(role,{})
        audit=(warp.get('post_render_transient_audit') or {}).get('final',{})
        if not source.get('attack_templates_path') or not source.get('events') or not audit.get('measured'):
            raise UnqualifiedSwap('Native references and final measured transient audit required for both decks')
        rows=[p for p in audit['measured'] if p.get('role')==role]
        recognized=set();observed_views={};errors=[]
        for p in rows:
            try:
                beat=p['beat'];observed=float(p['observed_seconds']);target=float(p['grid_output_seconds'])
            except (KeyError,TypeError,ValueError) as error:
                raise UnqualifiedSwap('Measured attack is missing its actual output and grid coordinates') from error
            if (type(beat)is not int or not 0<beat<count or not np.isfinite([observed,target]).all()
                    or abs((target-absolute[beat])*sample_rate)>.500001):
                raise UnqualifiedSwap('Measured attack is not bound to its exact shared grid point')
            error=observed-target
            if _timing_limit_exceeded(abs(error),TOLERANCE_SECONDS,reference_seconds=max(abs(target),abs(observed))):
                refusal=SwapRefused(f'{role} measured attack misses shared beat by {abs(error)*1000:.3f} ms')
                refusal.evidence={'stage':'independent final deck measured attack','role':role,'beat':beat,'delay_seconds':error,'tolerance_seconds':TOLERANCE_SECONDS}
                raise refusal
            recognized.add(beat);observed_views.setdefault(p.get('view','primary'),set()).add(beat);errors.append(abs(error))
        if len(recognized)<max(8,int(np.ceil(.25*(count-1)))):
            raise UnqualifiedSwap('Insufficient independently measured final deck coverage')
        required=required_bass_views(source)
        initial=set(source.get('native_mixture_reference',{}).get('initial_front_required_beats',[]))
        for view,needs in (('initial_front',initial),('bass_body',required['mixture']),('estimated_bass',required['estimate'])):
            if needs-observed_views.get(view,set()):
                raise UnqualifiedSwap(f'Mandatory native {view} not verified on {role}')
        reports[role]={'recognized_beat_indices':sorted(recognized),'maximum_error_seconds':max(errors),'required_views_verified':True}
    return {'passed':True,'per_deck':reports,'tolerance_seconds':TOLERANCE_SECONDS,
        'paired_unrouted_attacks_not_applicable':True,'actual_audible_paired_gate_required':True}


def audible_coverage(components, outgoing, incoming, gains, warps, timing, actual, clock, sample_rate, *, nonowner_quiet=None):
    """Stock local coverage floor, plus independently proven owned beats.

    Any audible routed residual (including an upper click after the low fade)
    stays eligible for the local audit; zero bass gain is not global silence.
    """
    n=len(outgoing);count,frames=_clock(clock,n)
    width=min(16,count);starts=sorted(set([*range(0,count-width+1,4),count-width]));result={}
    for role,side,deck in (('tail','out',outgoing),('head','in',incoming)):
        warp=warps[role];mapping=warp['input_output_beat_mapping'][role];offset=mapping[0]['output_seconds']
        # Use actual source-event frame keys, not rounded BPM or arbitrary detections.
        event_frames={round((e['output_seconds']-offset)*sample_rate):e['beat'] for e in warp['source_kick_alignment'][role]['events']}
        recognized=set();residuals=set()
        for view in actual.get('checks',[]):
            if view['role'].split(':')[0]!=role:continue
            for point in view['recognized']:
                beat=event_frames.get(round(point['seconds']*sample_rate))
                if beat is not None:
                    residuals.add(beat)
                    if abs(point['delay_seconds'])<=TOLERANCE_SECONDS+1e-12:recognized.add(beat)
            for t in view.get('unverified_source_seconds',[]):
                beat=event_frames.get(round(t*sample_rate))
                if beat is not None:residuals.add(beat)
        quiet_beats=set((nonowner_quiet or {}).get(role,[]))
        for gap in actual.get('unverified_routed_source_signatures',[]):
            if gap.get('role','').split(':')[0]!=role:continue
            beat=event_frames.get(round(gap['seconds']*sample_rate))
            # A changed raw *melody* in the same frequency band is not an
            # audible competing rhythm merely because it is nonquiet. Only
            # exclude a gap when the independently estimated exact routed
            # drum signal was actually measured below the original 5% floor
            # in both primary and bass bands. Recognized raw events and any
            # unresolved/nonquiet estimate remain subject to the gate.
            if beat is not None and beat not in quiet_beats:residuals.add(beat)
        recognized.intersection_update(timing['per_deck'][role]['recognized_beat_indices'])
        # Actual routed power plus native input floor; do not exempt an upper
        # residual merely because estimated-drums gain is zero.
        powers=[];native=[]
        for first,last in zip(frames[:-1],frames[1:]):
            block=components[role][first:last];original=deck[first:last]
            powers.append(float(np.mean(block*block,dtype=np.float64)));native.append(float(np.mean(original*original,dtype=np.float64)))
        floor=max(1e-12,max(native)*1e-4)
        # Owning deck: require local proof even for beats without known templates.
        # Non-owning deck: its melody may remain audible but must not by itself
        # create a nonexistent attack. Retain every actual native signature,
        # including ambiguous nonquiet signatures explicitly reported by stock
        # blend verification, regardless of the drum fader.
        audible={i for i in range(1,count) if powers[i]>floor and gains['drums_'+side][frames[i],0]>=.05}
        audible|=residuals.intersection(range(1,count))
        owned={i for i in audible if gains['drums_'+side][frames[i],0]>=.95}
        if len(owned&recognized)<8:
            raise UnqualifiedSwap(f'{role} has fewer than eight actually recognized owned attack beats')
        unknown=audible-recognized;longest=run=0;windows=[]
        for i in range(1,count):
            run=run+1 if i in unknown else 0;longest=max(longest,run)
        for first in starts:
            active=audible.intersection(range(first,first+width));known=active&recognized
            if len(active)<4:continue
            required=max(2,int(np.ceil(.25*len(active))))
            windows.append({'start_beat':first,'end_beat':first+width,'audible':len(active),'recognized':len(known),'required':required,'passed':len(known)>=required})
        if longest>8 or not all(row['passed'] for row in windows):
            error=UnqualifiedSwap(f'{role} has insufficient actual local rhythm coverage, including routed residuals')
            error.evidence={'stage':'actual routed local rhythm coverage','role':role,'recognized':sorted(recognized),'audible':sorted(audible),'unknown':sorted(unknown),'owned':sorted(owned),'residuals':sorted(residuals),'longest_unverified':longest,'windows':windows,'musical_refusal_proven':False}
            raise error
        result[role]={'audible_beat_indices':sorted(audible),'recognized_audible_beats':sorted(audible&recognized),
            'nonowner_quiet_estimate_beats':sorted(quiet_beats),
            'owned_recognized_beats':sorted(owned&recognized),'longest_unverified_audible_beats':longest,'windows':windows}
    return {'passed':True,'per_deck':result,'window_beats':width,'stride_beats':4,'minimum_local_fraction':.25}


def audit_own_routed_fronts(components, warps, actual, sample_rate, *, directory=None, ffmpeg='ffmpeg',
                           quiet_reference_stems=None,gains=None):
    """Supplement the original combined detector with an exact own-route view.

    Similar kicks can correlate highly with the other deck's stronger kick in
    the combined waveform. A shared reported delay can thus mask a true 4 ms
    difference when partial upper percussion leaked through the non-owning
    stem. The actual deterministic PCM contributions let us independently
    identify every declared audible native reference without pretending a
    quiet source participated. Native mixture/initial/bass templates are
    measured in the exact routed PCM. Estimated-drum templates must instead
    be measured in the same estimated-percussion family on that own routed
    PCM, not a different signal (the raw full-spectrum deck or final blend).
    The additional estimate cannot replace the independent native raw views.
    This is an additional gate, not
    a correction or an alternative way to pass the original combined gate.
    """
    from superdj.kick_grid import template_attack_rows
    from superdj.integrity import _timing_limit_exceeded
    from superdj.percussion import final_drum_estimates
    from pathlib import Path
    groups={};reports=[];pad=round(.2*sample_rate);estimates=None;estimate_proofs={}
    def missing(message, **evidence):
        error=UnqualifiedSwap(message)
        error.evidence={'stage':'actual own routed percussion observability',
            'tolerance_seconds':TOLERANCE_SECONDS,'musical_refusal_proven':False,**evidence}
        raise error
    def estimated_own_view(role):
        nonlocal estimates,estimate_proofs
        if estimates is None:
            if directory is None:
                missing('Estimated-drum reference needs an admitted source-specific estimate of the exact own routed PCM',role=role)
            # Both inputs are the exact known own-route contributions, not
            # either original deck, the pre-fader drum stems, or the blend.
            # Stock separation is keyed on these actual bytes; repeated
            # estimated-primary/bass checks share its single result.
            estimates,provenance=final_drum_estimates(components['tail'],components['head'],
                sample_rate,Path(directory)/'own-route-family-estimates',ffmpeg=ffmpeg)
            estimate_proofs={row.get('role'):row for row in provenance}
            for role_id,side in (('tail','out'),('head','in')):
                evidence=estimate_proofs.get(side,{})
                expected=pcm_sha256(components[role_id],sample_rate)
                estimated=np.asarray(estimates.get('drums_'+side))
                if (evidence.get('final_deck_pcm_sha256')!=expected or not evidence.get('provenance')
                        or evidence.get('estimated_not_ground_truth') is not True
                        or estimated.shape!=components[role_id].shape or not np.isfinite(estimated).all()):
                    missing('Own estimated-drum geometry or provenance does not bind the exact routed contribution',
                        role=role_id,expected_own_pcm_sha256=expected,
                        actual_own_pcm_sha256=evidence.get('final_deck_pcm_sha256'))
        side='out' if role=='tail' else 'in'
        return estimates['drums_'+side],estimate_proofs[side]
    for view in actual.get('checks',[]):
        role=view['role'].split(':')[0]
        suffix=view['role'].partition(':')[2]
        warp=warps[role];source=warp['source_kick_alignment'][role]
        offset=warp['input_output_beat_mapping'][role][0]['output_seconds']
        lookup={round((event['output_seconds']-offset)*sample_rate):i for i,event in enumerate(source['events'])}
        path_key={'':'attack_templates_path','bass_body':'bass_attack_templates_path',
            'initial_front':'initial_front_attack_templates_path','estimated_primary':'estimated_drum_attack_templates_path',
            'estimated_bass':'estimated_drum_bass_attack_templates_path'}.get(suffix)
        if path_key is None:missing('Unsupported actual audible reference view',role=view['role'])
        path=source.get(path_key)
        if suffix=='bass_body':path=warp.get('native_attack_preservation',{}).get('bass_mixture_attack_templates',{}).get(role) or path
        if not path:missing('Actual audible source reference is not independently bound',role=view['role'],reference_key=path_key)
        centres=[point['seconds'] for point in view.get('recognized',[])]
        if not centres:continue
        frame_keys=[round(t*sample_rate) for t in centres]
        if any(frame not in lookup for frame in frame_keys):missing('Actual audible timing row is not a known source event',role=view['role'],unknown_output_frames=[f for f in frame_keys if f not in lookup])
        with np.load(path) as archive:references=archive['templates'][[lookup[f] for f in frame_keys]]
        band=view['attack_band_hz'];minimum=.90 if list(band)==[35,180] or suffix=='initial_front' else .65
        estimated_family=suffix in ('estimated_primary','estimated_bass')
        if estimated_family:
            own_pcm,family_proof=estimated_own_view(role)
            family='estimated-percussion from exact own routed PCM'
        else:
            own_pcm=components[role];family_proof=None
            family='exact own routed native-mixture PCM'
        own_rows=template_attack_rows(np.pad(own_pcm,((pad,pad),(0,0))),sample_rate,
            [t+.2 for t in centres],references,minimum_correlation=minimum,attack_band_hz=band)
        points=[]
        for t,frame,row in zip(centres,frame_keys,own_rows):
            if not row['eligible']:
                missing('Combined recognized native reference does not independently identify the audible source in the matching own-route measurement family',
                    role=view['role'],measurement_family=family,reference_key=path_key,
                    output_seconds=t,output_frame=frame,template_correlation=row.get('template_correlation'),
                    alternative_peak_margin=row.get('alternative_peak_margin'),minimum_correlation=minimum,
                    candidate_delay_seconds=row['time']-.2-t if 'time' in row else None,
                    known_deck_estimate_provenance=family_proof)
            delay=row['time']-.2-t
            if _timing_limit_exceeded(abs(delay),TOLERANCE_SECONDS,reference_seconds=t):
                refusal=SwapRefused('Recognized audible own-source attack misses the shared clock after bass routing')
                refusal.evidence={'stage':'actual own routed individual percussion front','role':view['role'],
                    'measurement_family':family,'observed_output_seconds':t,'observed_delay_seconds':delay,
                    'template_correlation':row['template_correlation'],'tolerance_seconds':TOLERANCE_SECONDS}
                raise refusal
            points.append({'seconds':t,'delay_seconds':delay,'correlation':row['template_correlation']})
            groups.setdefault(frame,{}).setdefault(role,[]).append(delay)
        reports.append({'role':view['role'],'measured':points,'source_own_component_only':True,
            'measurement_family':family,'fresh_own_estimated_percussion_provenance':family_proof})
    coincident=[]
    for frame,points in groups.items():
        if set(points)!={'tail','head'}:continue
        error=max(abs(a-b) for a in points['tail'] for b in points['head'])
        if _timing_limit_exceeded(error,TOLERANCE_SECONDS,reference_seconds=frame/sample_rate):
            refusal=SwapRefused('Independently identified audible residual attacks disagree across the two exact routed source contributions')
            refusal.evidence={'stage':'actual own routed paired percussion fronts','coincident_output_seconds':frame/sample_rate,
                'maximum_pair_error_seconds':float(error),'observed_delays_by_deck':points,'tolerance_seconds':TOLERANCE_SECONDS}
            raise refusal
        coincident.append(error)
    if not reports:missing('No audible source references independently identified')
    quiet={};quiet_rows={}
    if quiet_reference_stems is not None:
        # The same source-specific estimate has already been obtained for
        # the independent estimated-family timing gate; no extra separation
        # when it is available. Compare two *actual* timed estimated drum
        # waveforms, not whole-spectrum melody against a drum template.
        from scipy.signal import butter,sosfiltfilt,resample_poly
        import math
        for role,side in (('tail','out'),('head','in')):
            source=warps[role]['source_kick_alignment'][role];offset=warps[role]['input_output_beat_mapping'][role][0]['output_seconds'];quiet[role]=[];quiet_rows[role]=[]
            candidates={round(x['seconds']*sample_rate)for x in actual.get('unverified_routed_source_signatures',[])if x.get('role','').split(':')[0]==role}
            recognized={round(x['seconds']*sample_rate)for view in actual.get('checks',[])if view['role'].split(':')[0]==role for x in view.get('recognized',[])};candidates-=recognized
            if not candidates:continue
            routed,_=estimated_own_view(role);native=np.asarray(quiet_reference_stems[side]);div=math.gcd(sample_rate,8000);values=[]
            if native.shape!=routed.shape:missing('Missing aligned pre-route percussion reference',role=role)
            native=resample_poly(native,8000//div,sample_rate//div,axis=0);routed=resample_poly(routed,8000//div,sample_rate//div,axis=0)
            for band in (source.get('attack_band_hz',[100,1400]),[35,180]):
                sos=butter(3,band,'bandpass',fs=8000,output='sos');values.append((sosfiltfilt(sos,native,axis=0),sosfiltfilt(sos,routed,axis=0),str(band)))
            for event in source['events']:
                t=event['output_seconds']-offset;frame=round(t*sample_rate);centre=round(t*8000);first=centre-96;last=centre+360
                if frame not in candidates or not 0<=frame<len(gains['drums_'+side])or gains['drums_'+side][frame,0]>=.05 or first<0 or last>len(native):continue
                proof=[]
                for ref,measured,band in values:
                    refp=float(np.mean(ref[first:last]**2));postp=float(np.mean(measured[first:last]**2));ratio=postp/refp if refp>1e-20 else None
                    proof.append({'band_hz':band,'reference_power':refp,'routed_power':postp,'power_ratio':ratio,'quiet':ratio is not None and ratio<.05**2})
                passed=all(x['quiet']for x in proof);quiet_rows[role].append({'beat':event['beat'],'views':proof,'quiet':passed})
                if passed:quiet[role].append(event['beat'])
    return {'passed':True,'checks':reports,'coincident_source_beats':len(coincident),
        'maximum_pair_error_seconds':max(coincident) if coincident else None,'tolerance_seconds':TOLERANCE_SECONDS,
        'nonowner_quiet_estimate_beats':quiet,'nonowner_quiet_evidence':quiet_rows,
        'nonowner_quiet_scope':'two independent bands of actual source-specific estimated percussion; not a proof of perfect source separation'}


def prepare_stem_packet(outgoing, incoming, sample_rate, directory, *, ffmpeg='ffmpeg'):
    """Fresh qualified runtime only: reuse the standard content-keyed Demucs
    result for both stems of each exact final deck. The caller must hold normal
    resource/storage admission for this directory. No heavyweight work occurs
    merely by importing the candidate, generating a catalogue, or preflighting.
    """
    import math
    from pathlib import Path
    import soundfile as sf
    from scipy.signal import resample_poly
    from superdj.execution import current
    from superdj.storage_budget import validate_storage_path
    from superdj.stems import configuration, separate
    session=current()
    if session is None:
        raise RuntimeError('Phrase bass swap stem preparation requires the admitted render session')
    directory=Path(directory).resolve();validate_storage_path(directory)
    config=configuration()
    if config is None:raise RuntimeError('Configured local Demucs runtime is required')
    cache=Path(session.root)/'final-percussion';validate_storage_path(cache)
    directory.mkdir(parents=True,exist_ok=True)
    packet={}
    # Sequential preparation avoids keeping both separation producers active.
    for side,pcm in (('out',outgoing),('in',incoming)):
        pcm=np.asarray(pcm,dtype='float32');key=pcm_sha256(pcm,sample_rate)
        source=directory/f'{side}-{key}.wav';validate_storage_path(source)
        if not source.exists():sf.write(source,pcm,sample_rate,subtype='FLOAT')
        else:
            previous,rate=sf.read(source,dtype='float32',always_2d=True)
            if rate!=sample_rate or pcm_sha256(previous,rate)!=key:
                raise RuntimeError('Content-keyed stage source differs from admitted final deck')
        estimate=separate(source,key,cache,config,ffmpeg)
        row={'final_deck_pcm_sha256':key,'estimated_not_ground_truth':True,
            'sample_rate':sample_rate,'provenance':estimate['provenance']}
        for label,path_key in (('drums','drums_path'),('vocals','path')):
            samples,rate=sf.read(estimate[path_key],dtype='float32',always_2d=True)
            if rate!=sample_rate:
                divisor=math.gcd(rate,sample_rate);samples=resample_poly(samples,sample_rate//divisor,rate//divisor,axis=0)
            if len(samples)>len(pcm):samples=samples[:len(pcm)]
            if samples.shape!=pcm.shape or not np.isfinite(samples).all():
                raise UnqualifiedSwap('Aligned estimate changed final deck sample geometry')
            row[label]=samples;row[label+'_sha256']=pcm_sha256(samples,sample_rate)
        packet[side]=row
    return packet


def render_candidate(outgoing, incoming, sample_rate, *, clock, phase, warps, binding, proof,
                    stem_packet, directory, style='zhilin', profile=None, ffmpeg='ffmpeg'):
    """One genuine audio attempt on exact aligned overlap and proven stems.

    Caller provides a final-deck stem packet from the configured separation
    adapter, bound to PCM and estimates by digest. Missing/model/service
    evidence is **not** a proven musical impossibility. This method does not
    write the running ladder or modify any input arrays. Its directory must be
    an admitted per-candidate directory from the normal runtime service.
    """
    boundary=choose_phrase_boundary(proof,clock,warps,binding,n=len(outgoing),sample_rate=sample_rate)
    return _render_bound_candidate(outgoing,incoming,sample_rate,clock=clock,phase=phase,warps=warps,binding=binding,
        boundary=boundary,stem_packet=stem_packet,directory=directory,style=style,profile=profile,ffmpeg=ffmpeg)


def render_technical_audition(outgoing, incoming, sample_rate, *, clock, phase, warps, binding,
                              beat, stem_packet,directory,style='zhilin',profile=None,ffmpeg='ffmpeg',stage_scope=None):
    """Sound-only experiment on a structural downbeat that is not reviewed.

    The production dispatcher cannot call this function. No semantic CUE
    identity is invented: this result is never a qualified ladder receipt.
    Its actual PCM undergoes the same checks as the production method.
    """
    count,frames=_clock(clock,len(outgoing))
    if type(beat)is not int or not 9<=beat<=count-8 or beat%4:raise UnqualifiedSwap('Technical audition requires an interior downbeat')
    boundary={'beat':beat,'output_frame':int(frames[beat]),'output_seconds':int(frames[beat])/sample_rate,
              'verified_source_coordinate':False,'semantic_phrase_verified':False,'technical_audition_only':True}
    mixed,result=_render_bound_candidate(outgoing,incoming,sample_rate,clock=clock,phase=phase,warps=warps,binding=binding,
        boundary=boundary,stem_packet=stem_packet,directory=directory,style=style,profile=profile,ffmpeg=ffmpeg,stage_scope=stage_scope)
    result['production_qualified']=False
    return mixed,result


def _render_bound_candidate(outgoing, incoming, sample_rate, *, clock, phase, warps, binding, boundary,
                            stem_packet, directory, style='zhilin', profile=None, ffmpeg='ffmpeg',stage_scope=None):
    from contextlib import nullcontext
    from superdj.percussion import verify_blended_fronts
    from superdj.transition_quality import audit_energy, audit_vocals
    from superdj.difficult_mix import audit_impulse
    outgoing=np.asarray(outgoing,dtype='float32');incoming=np.asarray(incoming,dtype='float32')
    if (outgoing.ndim!=2 or outgoing.shape[1]!=2 or outgoing.shape!=incoming.shape
            or not np.isfinite(outgoing).all() or not np.isfinite(incoming).all()):
        raise UnqualifiedSwap('Requires the two exact final aligned overlap decks')
    count,_=_clock(clock,len(outgoing))
    validate_final_binding(outgoing,incoming,sample_rate,warps,binding)
    timing=full_deck_timing(warps,clock,n=len(outgoing),sample_rate=sample_rate)
    for side,deck in (('out',outgoing),('in',incoming)):
        row=(stem_packet or {}).get(side,{})
        if (row.get('final_deck_pcm_sha256')!=pcm_sha256(deck,sample_rate)
                or row.get('estimated_not_ground_truth') is not True or not row.get('provenance')
                or row.get('sample_rate')!=sample_rate):
            raise UnqualifiedSwap('Demucs stem provenance is absent or belongs to another final deck')
        for name in ('drums','vocals'):
            array=np.asarray(row.get(name))
            if array.shape!=deck.shape or not np.isfinite(array).all() or row.get(name+'_sha256')!=pcm_sha256(array,sample_rate):
                raise UnqualifiedSwap('Estimated stem is absent, changed, or in another clock')
    gains,routing=phrase_gains(len(outgoing),sample_rate,clock,phase,boundary,style=style,profile=profile)
    mixed,components=routed_components(outgoing,incoming,sample_rate,gains,stem_packet['out']['drums'],stem_packet['in']['drums'])
    endpoint_error=float(max(np.max(abs(mixed[0]-outgoing[0])),np.max(abs(mixed[-1]-incoming[-1]))))
    if endpoint_error>2e-6:raise SwapRefused('Bass swap changed one of the native overlap endpoints')
    routing['endpoint_max_error']=endpoint_error
    try:
        with stage_scope('combined') if stage_scope is not None else nullcontext():
            checked,actual=verify_blended_fronts(mixed,sample_rate,warps['tail'],warps['head'],gains,directory,
                ffmpeg=ffmpeg,components=components,allow_pitch_changing_residual=False)
    except ValueError as exc:
        # Distinguish an explicitly measured late audible attack from missing
        # recognition or a programming fault. Unclassified faults propagate.
        evidence=getattr(exc,'evidence',{})
        if evidence.get('stage') in ('actual combined individual percussion front','actual combined paired percussion fronts'):
            refusal=SwapRefused(str(exc));refusal.evidence=evidence;raise refusal from exc
        if str(exc) in ('Combined percussion fronts remain unverified; review the source window',
                'Known native initial fronts remain unverified in the actual blend; review the source window',
                'Recovered bass attacks remain unverified in the actual blend; review the source window'):
            raise UnqualifiedSwap(str(exc)) from exc
        raise
    if actual.get('executed') is not True or actual.get('measurement_limit_seconds')!=TOLERANCE_SECONDS:
        raise UnqualifiedSwap('Actual source-aware recognition did not execute at the original tolerance')
    if actual.get('local_combined_waveform_refinements') or not np.array_equal(mixed,checked):
        raise AssertionError('Unexpected modification of the actual mix by verification')
    with stage_scope('own') if stage_scope is not None else nullcontext():
        own_timing=audit_own_routed_fronts(components,warps,actual,sample_rate,directory=directory,ffmpeg=ffmpeg,
            quiet_reference_stems={side:stem_packet[side]['drums']for side in ('out','in')},gains=gains)
    local=audible_coverage(components,outgoing,incoming,gains,warps,timing,actual,clock,sample_rate,nonowner_quiet=own_timing['nonowner_quiet_estimate_beats'])
    energy=audit_energy(outgoing,incoming,mixed,sample_rate)
    impulse=audit_impulse(outgoing,incoming,mixed,sample_rate)
    # The upper/mid accompaniment gains are exactly the normal Zhilin profile;
    # use the stock voice audit (same formula, limits, aligned stem estimates).
    if profile is not None and style=='zhilin':
        from superdj.zhilin import reference_profile
        expected=reference_profile()
        actual_profile=profile if isinstance(profile,dict) else reference_profile(profile)
        if any(not np.array_equal(expected[key],actual_profile[key]) for key in ('phase','mid_in','high_in','bass_shape')):
            raise UnqualifiedSwap('Explicit profile differs from the reference profile bound to the stock vocal audit')
    voice=audit_vocals(outgoing,incoming,mixed,sample_rate,stem_packet['out']['vocals'],stem_packet['in']['vocals'],
        {'beats':count,'frequency_processing':routing['ordinary_reference_curve']},style=style,beat_phase=phase)
    if not (energy['passed'] and voice['passed'] and impulse['passed']):
        refusal=SwapRefused('Actual bass swap failed unchanged sustained energy, impulse or competing voice checks')
        refusal.evidence={'energy':energy,'vocals':voice,'impulse':impulse};raise refusal
    return mixed,{'passed':True,'method':METHOD,'phrase_boundary':boundary,'routing':routing,
        'full_deck_timing':timing,'actual_blended_timing':actual,'actual_own_routed_timing':own_timing,'local_rhythm_coverage':local,
        'energy':energy,'vocals':voice,'impulse':impulse,'stock_timing_tolerance_seconds':TOLERANCE_SECONDS,
        'stem_provenance':{side:{k:v for k,v in stem_packet[side].items() if k not in ('drums','vocals')} for side in ('out','in')}}
