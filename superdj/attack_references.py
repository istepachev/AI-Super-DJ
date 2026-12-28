"""Compare rendered mixtures with native mixtures, retaining visible drum views."""
from pathlib import Path
import math
import numpy as np
import soundfile as sf
from scipy.signal import butter,sosfiltfilt,resample_poly
from .derived_audio import derived_scope


def retain_initial_front_references(path,audio,warp,role,source,sample_rate):
    """Keep a natively observable short onset separate from its louder body.

    The 12 ms leading context and 12 ms post-context identify the same source
    event. Native-ambiguous short windows never become timing controls or
    required output observations. Audio and the existing long templates stay intact.
    """
    from .kick_grid import template_attack_rows
    original=source.get('attack_templates_path')
    if not original or not source.get('events'):return
    with np.load(original) as archive:templates=archive['templates']
    if templates.ndim!=2 or templates.shape[1]<192:return
    initial=templates[:,:192].copy()
    centres=[e['source_seconds']-warp['trim_start_seconds'] for e in source['events']]
    band=source.get('attack_band_hz',[100,1400])
    if band[0]<100 and band[1]<1000:
        # A 24 ms fragment of a bass-focused clock does not establish a
        # distinct leading click. Coherent earlier fronts are selected before
        # this stage; retain the bass views and explicit leading uncertainty.
        contract=source.setdefault('native_mixture_reference',{})
        contract['initial_front_visible_beats']=[]
        contract['initial_front_required_beats']=[]
        contract['initial_front_status']='no independently established leading family in the selected bass-focused band'
        return
    native=template_attack_rows(audio,sample_rate,centres,initial,minimum_correlation=.90,attack_band_hz=band)
    visible=[e['beat'] for e,t,row in zip(source['events'],centres,native)
        if row['eligible'] and abs(row['time']-t)<=.003 and row.get('alternative_peak_margin',0)>=.05]
    target=Path(path).with_name(Path(path).stem+f'-{role}-initial-front.npz')
    np.savez_compressed(target,templates=initial.astype('float32'))
    source['initial_front_attack_templates_path']=str(target)
    contract=source.setdefault('native_mixture_reference',{})
    contract['initial_front_visible_beats']=visible
    # Fix a distributed native support set before seeing any backend output.
    # All recognized fronts, including those outside this set, still enter
    # the maximum-error audit. Unrecognized output shapes remain explicit.
    candidates=[i for i,e in enumerate(source['events'])if e['beat'] in set(visible)]
    required=[]
    if candidates:
        times=np.asarray([source['events'][i]['source_seconds'] for i in candidates])
        boundaries=np.linspace(float(times.min()),float(times.max())+1e-8,min(8,len(candidates))+1)
        for first,last in zip(boundaries[:-1],boundaries[1:]):
            group=[i for i in candidates if first<=source['events'][i]['source_seconds']<last]
            if not group:continue
            def strength(i):
                short=float(np.mean(np.square(initial[i,96:],dtype='float64')))
                full=float(np.mean(np.square(templates[i],dtype='float64')))
                return short/max(full,1e-20)*native[i].get('alternative_peak_margin',0.)
            chosen=max(group,key=strength);required.append(source['events'][chosen]['beat'])
        if len(required)<min(8,len(candidates)):
            remaining=sorted((i for i in candidates if source['events'][i]['beat'] not in required),key=lambda i:native[i].get('alternative_peak_margin',0.),reverse=True)
            required.extend(source['events'][i]['beat']for i in remaining[:min(8,len(candidates))-len(required)])
    contract['initial_front_required_beats']=sorted(required)
    contract['initial_front_status']='native support set fixed before stretching; every recognized output front retains the unchanged timing bound'
    contract['visibility']['initial_front']=[{'beat':e['beat'],'recognized_in_native_mixture':e['beat'] in visible,
        'template_correlation':row.get('template_correlation'),'alternative_peak_margin':row.get('alternative_peak_margin'),
        'native_reference_delay_seconds':row['time']-t}for e,t,row in zip(source['events'],centres,native)]


def _distributed_reference_support(events,visible,rows,*,maximum=8):
    """Fixed source-only support across the entire observed time span."""
    candidates=[i for i,e in enumerate(events) if e['beat'] in visible]
    if not candidates:return []
    times=np.asarray([events[i]['source_seconds'] for i in candidates],dtype=float)
    count=min(maximum,len(candidates));boundaries=np.linspace(float(times.min()),float(times.max())+1e-8,count+1)
    selected=[]
    for first,last in zip(boundaries[:-1],boundaries[1:]):
        group=[i for i in candidates if first<=events[i]['source_seconds']<last]
        if group:
            i=max(group,key=lambda k:(rows[k].get('alternative_peak_margin',0.),rows[k].get('template_correlation',0.),-k))
            selected.append(events[i]['beat'])
    if len(selected)<count:
        remaining=sorted((i for i in candidates if events[i]['beat'] not in selected),
                         key=lambda k:(rows[k].get('alternative_peak_margin',0.),rows[k].get('template_correlation',0.),-k),reverse=True)
        selected.extend(events[i]['beat']for i in remaining[:count-len(selected)])
    return sorted(selected)


def retain_canonical_front_references(audio,warp,role,source,sample_rate):
    """The same causal, source-bound reference used for native and timed PCM.

    A long reference establishes identity; the independent 24ms prefix
    establishes the leading front. Neither can replace the other. The legacy
    native support set is never silently removed. All decisions take place on
    the exact prepared input before the first stretch.
    """
    primary_path=source.get('canonical_front_attack_templates_path')
    initial_path=source.get('canonical_initial_front_attack_templates_path')
    if not primary_path and not initial_path:return
    if not primary_path or not initial_path:
        raise ValueError('Incomplete confirmed canonical native front reference pair')
    from .native_onset_grid import (REFERENCE_BAND,REFERENCE_PRE,REFERENCE_FULL_POST,
        REFERENCE_INITIAL_POST,match_reference_templates)
    from .integrity import _timing_limit_exceeded
    from .timing_safety import SourceWindowFailure
    events=source.get('events')or []
    with np.load(primary_path)as saved:full=saved['templates']
    with np.load(initial_path)as saved:initial=saved['templates']
    if (full.shape!=(len(events),REFERENCE_PRE+REFERENCE_FULL_POST)
            or initial.shape!=(len(events),REFERENCE_PRE+REFERENCE_INITIAL_POST)
            or not np.isfinite(full).all() or not np.isfinite(initial).all()
            or not np.array_equal(initial,full[:,:REFERENCE_PRE+REFERENCE_INITIAL_POST])):
        raise ValueError('Canonical leading-front reference is not the exact short prefix of its identified full event')
    centres=[e['source_seconds']-warp['trim_start_seconds'] for e in events]
    full_rows=match_reference_templates(audio,sample_rate,centres,full,band=REFERENCE_BAND,
        minimum_correlation=.90,minimum_margin=.02)
    # Keep the existing stricter native short-reference uniqueness (.05).
    initial_rows=match_reference_templates(audio,sample_rate,centres,initial,band=REFERENCE_BAND,
        minimum_correlation=.90,minimum_margin=.05)
    if len(full_rows)!=len(events)or len(initial_rows)!=len(events):
        raise ValueError('Canonical native reference results changed event count')
    visible_full=set();visible_initial=set();full_report=[];initial_report=[];contradictions=[]
    for event,centre,a,b in zip(events,centres,full_rows,initial_rows):
        beat=event['beat']; scale=max(1.,abs(centre),abs(a['time']),abs(b['time']))
        full_late=a['eligible'] and _timing_limit_exceeded(abs(a['time']-centre),.003,reference_seconds=scale)
        initial_late=b['eligible'] and _timing_limit_exceeded(abs(b['time']-centre),.003,reference_seconds=scale)
        disagree=a['eligible']and b['eligible']and _timing_limit_exceeded(abs(a['time']-b['time']),.003,reference_seconds=scale)
        if full_late or initial_late or disagree:
            contradictions.append({'beat':beat,'full':a,'initial':b,'expected_seconds':centre,
                                   'full_late':bool(full_late),'initial_late':bool(initial_late),'identity_timing_disagreement':bool(disagree)})
        full_ok=bool(a['eligible'] and not full_late)
        initial_ok=bool(full_ok and b['eligible'] and not initial_late and not disagree)
        if full_ok:visible_full.add(beat)
        if initial_ok:visible_initial.add(beat)
        details=lambda row,ok:{'beat':beat,'recognized_in_native_mixture':ok,
            'template_correlation':row.get('template_correlation'),'alternative_peak_margin':row.get('alternative_peak_margin'),
            'native_reference_delay_seconds':row['time']-centre}
        full_report.append(details(a,full_ok));initial_report.append(details(b,initial_ok))
    if contradictions:
        raise SourceWindowFailure('Confirmed canonical native references contain a measured front identity/timing contradiction',role=role,
            evidence={'canonical_native_reference_contradictions':contradictions,'stretch_not_started':True,'timing_gate_relaxed':False})
    if len(events)>=8 and len(visible_full)<8:
        raise SourceWindowFailure('Confirmed canonical native reference has insufficient independently recognizable primary support',role=role,
            evidence={'canonical_primary_visible_beats':sorted(visible_full),'source_events':len(events),'stretch_not_started':True,'timing_gate_relaxed':False})
    contract=source.setdefault('native_mixture_reference',{})
    legacy_visible=set(contract.get('initial_front_visible_beats',[]));legacy_required=set(contract.get('initial_front_required_beats',[]))
    canonical_required=set(_distributed_reference_support(events,visible_initial,initial_rows))
    # A previous required leading-front identity that also has a canonical
    # native reference remains required, not just counted in an aggregate.
    canonical_required.update(legacy_required&visible_initial)
    primary_required=set(_distributed_reference_support(events,visible_full,full_rows))
    primary_required.update(canonical_required)
    contract.update(legacy_initial_front_visible_beats=sorted(legacy_visible),
                    legacy_initial_front_required_beats=sorted(legacy_required),
                    canonical_primary_visible_beats=sorted(visible_full),
                    canonical_primary_required_beats=sorted(primary_required),
                    canonical_initial_front_visible_beats=sorted(visible_initial),
                    canonical_initial_front_required_beats=sorted(canonical_required),
                    initial_front_visible_beats=sorted(legacy_visible|visible_initial),
                    initial_front_required_beats=sorted(legacy_required|canonical_required),
                    canonical_front_reference_method='same prepared causal full identity and independent 12ms pre + 12ms post short leading-front prefix; no timing threshold relaxed')
    contract.setdefault('visibility',{})['canonical_primary']=full_report
    contract['visibility']['canonical_initial_front']=initial_report

    # Keep the 8 kHz identity contract and independently retain the physical
    # rise at the actual prepared rate, when the same event supports it.
    from .native_onset_references import _save
    from .native_sample_timing import retain_sample_fronts
    samples,frames,offsets=retain_sample_fronts(audio,sample_rate,centres,(
        i for i,event in enumerate(events) if event['beat'] in visible_initial))
    if any(frame is not None for frame in frames):
        path=Path(initial_path)
        source['pcm_front_attack_templates_path']=_save(path.with_name(path.stem+'-pcm.npz'),samples)
        source['prepared_pcm_front_frames']=frames
        source['prepared_pcm_front_offsets']=offsets


@derived_scope()
def retain_mixture_references(path,warp,sample_rate):
    """Change measurement references only; never edit audio or attack positions.

    A separator estimate is useful for discovery. It is not the waveform fed
    to the stretcher. Its signature can already be masked in the native mix.
    Keep independently visible signatures as additional contradiction checks.
    """
    from .kick_grid import template_attack_rows
    with sf.SoundFile(path) as source:
        if source.samplerate!=sample_rate:raise ValueError('Native mixture reference rate mismatch')
        audio=source.read(dtype='float32',always_2d=True)
    divisor=math.gcd(sample_rate,8000)
    mono=resample_poly(audio.mean(axis=1),8000//divisor,sample_rate//divisor)
    filtered={}
    for role,source in warp.get('source_kick_alignment',{}).items():
        if source.get('evidence') not in ('estimated drums','original mixture') or not source.get('attack_templates_path') or not source.get('events'):continue
        events=source['events'];centres=[p['source_seconds']-warp['trim_start_seconds'] for p in events]
        contract={'comparison_signal':'the exact prepared native mixture fed to the stretcher',
            'estimated_drum_discovery_retained':source.get('evidence')=='estimated drums','audio_edited':False,
            'scope':'mixture context timing; masked isolated percussion remains uncertain',
            'primary_visible_beats':[],'bass_visible_beats':[],'visibility':{}}
        if source.get('evidence')=='original mixture':
            # These references already come from the native mixture. Calibrate
            # bass observability without labelling a second copy independent.
            if source.get('bass_attack_templates_path'):
                with np.load(source['bass_attack_templates_path']) as saved:templates=saved['templates']
                native=template_attack_rows(audio,sample_rate,centres,templates,
                    minimum_correlation=.90,attack_band_hz=(35,180))
                contract['mixture_bass_visible_beats']=[p['beat'] for p,t,row in zip(events,centres,native)
                    if row['eligible'] and abs(row['time']-t)<=.003]
                contract['visibility']['mixture_bass']=[{'beat':p['beat'],'recognized_in_native_mixture':bool(row['eligible']),
                    'template_correlation':row.get('template_correlation'),'alternative_peak_margin':row.get('alternative_peak_margin'),
                    'native_reference_delay_seconds':row['time']-t} for p,t,row in zip(events,centres,native)]
            source['native_mixture_reference']=contract
            retain_initial_front_references(path,audio,warp,role,source,sample_rate)
            retain_canonical_front_references(audio,warp,role,source,sample_rate)
            continue
        for label,key,band,minimum in [('primary','attack_templates_path',source.get('attack_band_hz',[100,1400]),.65),
                                      ('bass','bass_attack_templates_path',[35,180],.90)]:
            if not source.get(key):continue
            previous=source[key]
            with np.load(previous) as archive:drum_templates=archive['templates']
            baseline=template_attack_rows(audio,sample_rate,centres,drum_templates,
                minimum_correlation=minimum,attack_band_hz=band)
            contract['visibility'][label]=[{'beat':p['beat'],'recognized_in_native_mixture':bool(row['eligible']),
                'template_correlation':row['template_correlation'],'alternative_peak_margin':row['alternative_peak_margin'],
                'native_reference_delay_seconds':row['time']-t}
                for p,t,row in zip(events,centres,baseline)]
            contract[label+'_visible_beats']=[p['beat'] for p,t,row in zip(events,centres,baseline)
                if row['eligible'] and abs(row['time']-t)<=.003]
            frequency=tuple(band)
            if frequency not in filtered:filtered[frequency]=sosfiltfilt(butter(3,band,btype='bandpass',fs=8000,output='sos'),mono)
            signal=filtered[frequency];templates=[]
            for t in centres:
                center=round(t*8000)
                if center<96 or center+360>len(signal):raise ValueError('Native mixture attack reference lacks source context')
                templates.append(signal[center-96:center+360])
            target=Path(path).with_name(Path(path).stem+f'-{role}-native-mixture-{label}.npz')
            np.savez_compressed(target,templates=np.asarray(templates,dtype='float32'))
            if label=='bass':
                native=template_attack_rows(audio,sample_rate,centres,np.asarray(templates,dtype='float32'),
                    minimum_correlation=.90,attack_band_hz=band)
                contract['mixture_bass_visible_beats']=[p['beat'] for p,t,row in zip(events,centres,native)
                    if row['eligible'] and abs(row['time']-t)<=.003]
                contract['visibility']['mixture_bass']=[{'beat':p['beat'],'recognized_in_native_mixture':bool(row['eligible']),
                    'template_correlation':row.get('template_correlation'),'alternative_peak_margin':row.get('alternative_peak_margin'),
                    'native_reference_delay_seconds':row['time']-t} for p,t,row in zip(events,centres,native)]
            source['estimated_drum_'+key]=previous
            source[key]=str(target)
        contract['unresolved_estimated_bass_beats']=[p['beat'] for p in events if p['beat'] not in contract['bass_visible_beats']]
        source['native_mixture_reference']=contract
        retain_initial_front_references(path,audio,warp,role,source,sample_rate)
        retain_canonical_front_references(audio,warp,role,source,sample_rate)
    return warp
