"""Independent PCM identity and preservation checks before delivery."""
import hashlib
import math
import numpy as np
import soundfile as sf


class WitnessWriter:
    def __init__(self, output):
        self.output = output
        self.digest = hashlib.sha256()
        self.frames = 0

    def write(self, audio):
        block = np.asarray(audio, dtype='<f4')
        if block.ndim != 2 or not np.isfinite(block).all():
            raise ValueError('Invalid assembled PCM block')
        self.digest.update(block.tobytes())
        self.frames += len(block)
        self.output.write(audio)


def _timing_limit_exceeded(value,limit,*,reference_seconds):
    """Compare measured time differences without promoting roundoff to drift.

    Subtracting second-valued timestamps loses precision at the scale of those
    timestamps. Bound only that floating-point arithmetic, many orders below
    one detector sample; the acoustic tolerance itself remains unchanged.
    """
    if not np.isfinite([value,limit,reference_seconds]).all() or value<0 or limit<0:
        raise ValueError('Timing comparison requires finite nonnegative errors and limit')
    uncertainty=8*np.finfo(float).eps*max(1.,abs(reference_seconds))
    return value>limit and value-limit>uncertainty


def verify_exported_pcm(master, encoded, *, gain_db=0.):
    """Every FLAC frame must match the master, allowing only declared quantization."""
    peak_error = 0.
    frames = 0
    with sf.SoundFile(master) as source, sf.SoundFile(encoded) as output:
        if (source.frames, source.samplerate, source.channels) != (output.frames, output.samplerate, output.channels):
            raise ValueError('Encoded PCM changed frame count, rate or channels')
        if output.format != 'FLAC' or output.subtype != 'PCM_24':
            raise ValueError('Delivery requires verified 24-bit FLAC')
        exact = source.subtype == 'PCM_24' and gain_db == 0
        gain = 10**(float(f'{gain_db:.4f}')/20)
        for block in source.blocks(blocksize=262144, dtype='float64', always_2d=True):
            actual = output.read(len(block), dtype='float64', always_2d=True)
            expected = block*gain
            if not np.isfinite(actual).all() or not np.isfinite(expected).all():
                raise ValueError('Invalid PCM during export verification')
            error = float(np.max(np.abs(actual-expected)))
            if error > (0. if exact else 3/2**23):
                raise ValueError('Encoded PCM differs from the declared master; timing or sample data changed')
            peak_error = max(peak_error,error)
            frames += len(block)
    return {'verified':True,'frames':frames,'exact_pcm':exact,
            'maximum_sample_error':peak_error,'declared_gain_db':gain_db,
            'comparison':'every decoded sample against the master; quantization only when required'}


def _master_canonical_fronts(native, processed, sample_rate, edge, first, tolerance):
    """Preserve actual mixed fronts already identified with the source contract.

    Use the actual premix waveform at the observed attack, not a new local
    novelty peak or the theoretical grid. A front known only from an isolated
    contribution cannot be newly attributed in the mastered mixture.
    """
    from .derived_audio import derived_scope
    from .native_onset_grid import (causal_reference_band, reference_templates,
                                    match_reference_templates, REFERENCE_BAND)

    events=[]
    for check in (edge.get('blended_front_audit') or {}).get('checks', []):
        if not check.get('role','').endswith(':canonical_initial_front'):continue
        for row in check.get('recognized', []):
            if row.get('raw_mixture_identity_confirmed') is not True:continue
            offset=float(row['seconds']);delay=float(row['delay_seconds'])
            absolute=edge['set_start_frame']/sample_rate+offset
            if (not np.isfinite([offset,delay]).all() or offset<0
                    or offset>(edge['set_end_frame']-edge['set_start_frame'])/sample_rate
                    or _timing_limit_exceeded(abs(delay),tolerance,reference_seconds=absolute)):
                raise ValueError('Canonical blend does not contain a passing acoustic front')
            events.append((absolute+delay-first/sample_rate, absolute, delay, check['role']))
    if not events:return None

    @derived_scope()
    def measure():
        centres=[row[0] for row in events]
        band=causal_reference_band(native,sample_rate,REFERENCE_BAND)
        results=[[] for _ in events]
        for kind,margin in (('initial',.02),('full',.02)):
            templates,indices=reference_templates(band,centres,kind=kind)
            if indices!=list(range(len(events))):
                raise ValueError('Canonical front lacks complete premix context before mastering')
            before=match_reference_templates(native,sample_rate,centres,templates,
                    minimum_correlation=.90,minimum_margin=margin)
            after=match_reference_templates(processed,sample_rate,centres,templates,
                    minimum_correlation=.90,minimum_margin=margin)
            for i,(base,row) in enumerate(zip(before,after)):
                centre,absolute,prior,role=events[i]
                if not base['eligible'] or abs(base['time']-centre)>1/8000+1e-10 or not row['eligible']:
                    raise ValueError('Mastered canonical percussion front remains ambiguous')
                delay=row['time']-centre
                if _timing_limit_exceeded(abs(prior)+abs(delay),tolerance,reference_seconds=absolute):
                    raise ValueError('Mastered canonical percussion no longer meets the shared clock tolerance')
                results[i].append({'view':kind,'delay_seconds':delay,'correlation':row['template_correlation'],
                    'alternative_peak_margin':row['alternative_peak_margin']})
        return [{'role':event[3],'frame':round(event[1]*sample_rate),'prior_blend_delay_seconds':event[2],
                 'maximum_additional_delay_seconds':max(abs(r['delay_seconds']) for r in views),'views':views}
                for event,views in zip(events,results)]

    return measure()


def _master_native_estimate_witnesses(native,processed,sample_rate,edge,first,tolerance):
    """Preserve a separately proven native body at its physical mixed time."""
    from .derived_audio import derived_scope
    from .kick_grid import attack_band,template_attack_rows
    from .native_onset_grid import reference_templates

    events=[]
    for check in (edge.get('blended_front_audit') or {}).get('checks',[]):
        if not check.get('witness_only'):continue
        for row in check.get('recognized',[]):
            if row.get('raw_mixture_identity_confirmed') is not True:continue
            offset=float(row['seconds']);prior=float(row['delay_seconds'])
            absolute=edge['set_start_frame']/sample_rate+offset
            if (not np.isfinite([offset,prior]).all() or offset<0
                    or offset>(edge['set_end_frame']-edge['set_start_frame'])/sample_rate
                    or _timing_limit_exceeded(abs(prior),tolerance,reference_seconds=absolute)):
                raise ValueError('Historical mixed bass witness lacks a passing physical timing audit')
            events.append((absolute+prior-first/sample_rate,absolute,prior,check['role']))
    if not events:return None

    @derived_scope()
    def measure():
        centres=[row[0] for row in events];band=(35,180)
        templates,indices=reference_templates(attack_band(native,sample_rate,band),centres,kind='full')
        if indices!=list(range(len(events))):raise ValueError('Historical mixed bass witness lacks complete premix context')
        before=template_attack_rows(native,sample_rate,centres,templates,minimum_correlation=.90,attack_band_hz=band)
        after=template_attack_rows(processed,sample_rate,centres,templates,minimum_correlation=.90,attack_band_hz=band)
        out=[]
        for (centre,absolute,prior,role),base,row in zip(events,before,after):
            if not base['eligible'] or abs(base['time']-centre)>1/8000+1e-10 or not row['eligible']:
                raise ValueError('Mastered historical bass witness remains ambiguous')
            delay=row['time']-centre
            if _timing_limit_exceeded(abs(prior)+abs(delay),tolerance,reference_seconds=absolute):
                raise ValueError('Mastered historical bass witness no longer meets its physical timing tolerance')
            out.append({'role':role,'frame':round(absolute*sample_rate),'witness_only':True,
                        'prior_blend_delay_seconds':prior,'additional_delay_seconds':delay,
                        'correlation':row['template_correlation'],'alternative_peak_margin':row['alternative_peak_margin']})
        return out
    return measure()


def verify_master_rhythm(reference, master, rendered, *, tolerance_seconds=.003):
    """Verify known shared-clock events survived mastering; uncertainty stops delivery.

    This preserves an already checked mix. It does not discover every possible
    percussion event or turn sparse recognition into a universal quality claim.
    """
    from scipy.signal import resample_poly, butter, sosfiltfilt, correlate
    reports=[]
    tracks={t['id']:t for t in rendered['tracks']}
    with sf.SoundFile(reference) as original, sf.SoundFile(master) as processed:
        if (original.frames,original.samplerate,original.channels)!=(processed.frames,processed.samplerate,processed.channels):
            raise ValueError('Mastering changed set timing or channels')
        sr=original.samplerate
        for edge in rendered['transitions']:
            if edge.get('tempo_technique')!='shared_phase_sync':
                continue
            events={}
            for identity,role in ((edge['from'],'tail'),(edge['to'],'head')):
                track=tracks[identity]
                audit=(track.get('warp') or {}).get('post_render_transient_audit',{}).get('final',{})
                source_error = audit.get('maximum_measured_drift_seconds')
                source_reference = max((abs(p['grid_output_seconds']) for p in audit.get('measured', [])), default=0.)
                if source_error is None or _timing_limit_exceeded(source_error, tolerance_seconds,
                        reference_seconds=source_reference):
                    raise ValueError('Shared-phase transition lacks a passing acoustic audit')
                for point in audit.get('measured',[]):
                    if point['role']==role:
                        frame=round((track['set_start_seconds']+point['grid_output_seconds'])*sr)
                        events[frame]=max(events.get(frame,0.),abs(point['delay_seconds']))
            if not events:
                raise ValueError('No recognized attacks to verify after mastering')
            first=max(0,edge['set_start_frame']-sr)
            last=min(original.frames,edge['set_end_frame']+sr)
            original.seek(first);processed.seek(first)
            a=original.read(last-first,dtype='float64',always_2d=True)
            b=processed.read(last-first,dtype='float64',always_2d=True)
            canonical=_master_canonical_fronts(a,b,sr,edge,first,tolerance_seconds)
            witnesses=_master_native_estimate_witnesses(a,b,sr,edge,first,tolerance_seconds)
            divisor=math.gcd(sr,8000)
            a=resample_poly(a.mean(axis=1),8000//divisor,sr//divisor)
            b=resample_poly(b.mean(axis=1),8000//divisor,sr//divisor)
            measured=[];unresolved=[]
            bands=[(100,1400),(35,180)]
            filtered=[(sosfiltfilt(butter(3,band,btype='bandpass',fs=8000,output='sos'),a),
                       sosfiltfilt(butter(3,band,btype='bandpass',fs=8000,output='sos'),b)) for band in bands]
            for frame,prior_error in sorted(events.items()):
                center=round((frame-first)*8000/sr)
                choices=[]
                for band,(x,y) in zip(bands,filtered):
                    pre,post,search=160,640,40
                    lo,hi=center-pre,center+post
                    if lo-search<0 or hi+search>len(y):
                        continue
                    template=x[lo:hi]
                    region=y[lo-search:hi+search]
                    cross=correlate(region,template,mode='valid',method='direct')
                    power=np.convolve(region**2,np.ones(len(template)),mode='valid')
                    score=cross/np.sqrt(np.maximum(power*np.sum(template**2),1e-30))
                    peak=int(np.argmax(score));others=np.abs(np.arange(len(score))-peak)>8
                    margin=float(score[peak]-max(score[others])) if others.any() else 1.
                    if score[peak]>=.90 and margin>=.01:
                        choices.append({'delay_seconds':(peak-search)/8000,'correlation':float(score[peak]),'band_hz':list(band)})
                if not choices:
                    unresolved.append(frame)
                    continue
                if any(_timing_limit_exceeded(abs(p['delay_seconds'])+prior_error,tolerance_seconds,
                        reference_seconds=frame/sr) for p in choices):
                    raise ValueError('Mastered percussion no longer meets the shared clock tolerance')
                measured.append({'frame':frame,'views':choices})
            if unresolved:
                raise ValueError('Mastered attacks remain ambiguous; cannot certify rhythm preservation')
            report={'from':edge['from'],'to':edge['to'],'verified_events':len(measured),
                'maximum_additional_delay_seconds':max(abs(v['delay_seconds']) for p in measured for v in p['views']),
                'events':measured}
            if canonical:
                report['canonical_mixed_fronts']=canonical
                report['maximum_additional_delay_seconds']=max(report['maximum_additional_delay_seconds'],
                    max(row['maximum_additional_delay_seconds'] for row in canonical))
            if witnesses:
                report['historical_mixed_bass_witnesses']=witnesses
                report['maximum_additional_delay_seconds']=max(report['maximum_additional_delay_seconds'],
                    max(abs(row['additional_delay_seconds']) for row in witnesses))
            reports.append(report)
    return {'verified':True,'tolerance_seconds':tolerance_seconds,'transitions':reports,
            'scope':'preservation of recognized attacks in previously verified shared-phase overlaps'}
