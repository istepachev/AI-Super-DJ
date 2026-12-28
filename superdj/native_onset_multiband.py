"""Conservative source-clock recovery when the low-body pulse is not periodic.

A bright/upper periodic seed is a search window only. Timing is fitted from
original-rate causal raw fronts, independently checked against upper and
bright novelty families, and validated in time zones excluded from training.
The neural model supplies only ordinal/metrical association, never timestamps.
Bass bodies remain separate observations and do not determine the clock.
"""
from __future__ import annotations

from collections import Counter
import math

import numpy as np
from scipy.signal import find_peaks


METHOD='independent_multiband_causal_fallback_v1'


def _event(novelty,peak,lo,hi,reference,minimum_prominence,minimum_strength):
    from .native_onset_grid import ANALYSIS_RATE,_onset
    if hi-lo<24 or not lo+3<peak<hi-3 or reference<=1e-12:return None
    value=float(novelty[peak]);prom=value/max(float(np.percentile(novelty[lo:hi],75)),1e-20)
    if value<minimum_strength*reference or prom<minimum_prominence:return None
    onset=_onset(novelty,peak,lo,ANALYSIS_RATE)
    return {'onset':int(onset),'peak':int(peak),'strength':value,'prominence':prom}


def _raw_candidate(native,sr,bright,upper_event,bright_ref):
    from .native_onset_grid import ANALYSIS_RATE,causal_raw_front
    ar=ANALYSIS_RATE;a=upper_event['onset'];lo=max(0,a-round(.020*ar));hi=min(len(bright),a+round(.025*ar))
    if hi-lo<24:return None
    peak=lo+int(np.argmax(bright[lo:hi]));b=_event(bright,peak,lo,hi,bright_ref,2.5,.12)
    if b is None or abs(b['onset']-a)>.018*ar:return None
    raw=causal_raw_front(native,sr,a/ar)
    if not raw or raw.get('raw_onset_sample') is None:return None
    return {'upper':upper_event,'bright':b,'raw':raw,'time':raw['raw_onset_sample']/sr}


def _body(views,raw_time,sr,low_ref,body_ref):
    from .native_onset_grid import ANALYSIS_RATE
    ar=ANALYSIS_RATE;energy,novelty=views['low'];c=round(raw_time*ar)
    lo=max(0,c-round(.015*ar));hi=min(len(novelty),c+round(.100*ar))
    if hi-lo<24 or not low_ref or low_ref<=1e-12 or body_ref<=1e-12:return None
    peak=lo+int(np.argmax(novelty[lo:hi]));event=_event(novelty,peak,lo,hi,low_ref,4,.12)
    if event is None:return None
    end=min(len(energy),peak+round(.058*ar))
    if end<=peak:return None
    body=peak+int(np.argmax(energy[peak:end]))
    if float(energy[body])<.06*body_ref:return None
    return {'peak_sample':round(peak/ar*sr),'body_sample':round(body/ar*sr),
            'peak_seconds':peak/ar,'prominence':event['prominence']}


def _rows(native,sr,views,period,phase,duration,nominal):
    from .native_onset_grid import ANALYSIS_RATE,_held,_training_percentile
    ar=ANALYSIS_RATE;upper=views['upper'][1];bright=views['bright'][1]
    upper_ref=_training_percentile(upper,98,nominal);bright_ref=_training_percentile(bright,98,nominal)
    radius=round(min(.095,.20*nominal)*ar);rows=[]
    for k in range(math.ceil(-phase/period),math.floor((duration-phase)/period)+1):
        centre=phase+k*period;c=round(centre*ar);lo=max(0,c-radius);hi=min(len(upper),c+radius)
        if hi-lo<24:continue
        p=lo+int(np.argmax(upper[lo:hi]));u=_event(upper,p,lo,hi,upper_ref,4,.12)
        if u is None:continue
        front=_raw_candidate(native,sr,bright,u,bright_ref)
        alternates=[]
        # Preserve competing strong physical attacks. A distinct recurrent
        # quarter family could be a flam or offbeat; strength alone cannot
        # resolve it. Limit the search to two additional local events.
        peaks,_=find_peaks(upper[lo:hi],distance=round(.020*ar));peaks=peaks+lo
        eligible=sorted((int(x) for x in peaks if abs(int(x)-p)>=round(.025*ar) and upper[x]>=.65*upper[p]),
                        key=lambda x:(-float(upper[x]),x))[:2]
        for q in eligible:
            candidate=_event(upper,q,lo,hi,upper_ref,4,.12)
            if candidate is None:continue
            x=_raw_candidate(native,sr,bright,candidate,bright_ref)
            if x is None:continue
            if front is None or abs(x['time']-front['time'])>=.020:alternates.append(x)
        # Missing or ambiguous direct evidence is not fitted. A weak/absent
        # strongest physical front does not promote an unrelated alternative.
        if front is None:continue
        # A filter's leading/lagging peak must not move data across a
        # withheld zone boundary and accidentally turn held-out evidence
        # into training. Protect both the search and raw time coordinates.
        held=bool(_held_near(centre,nominal,.020) or _held_near(front['time'],nominal,.020))
        rows.append({'k':k,'centre':centre,'front':front,'alternates':alternates,'holdout':held})
    return rows


def _fit(rows,period,phase,nominal,duration):
    from .native_onset_grid import UnconfirmedGrid,_robust_fit,_zone
    train=[r for r in rows if not r['holdout']]
    if len(train)<24:raise UnconfirmedGrid('Insufficient independent multiband causal training events')
    offsets=np.asarray([r['front']['time']-r['centre'] for r in train]);
    # A coarse frequency phase can drift a few ms over a long recording.
    # The densest local cluster initializes an independent raw sample fit;
    # all training zones are then reconsidered against that fitted line.
    q=max(np.arange(-.100,.1001,.001),key=lambda d:(int(np.sum(abs(offsets-d)<=.004)),-abs(float(d))))
    chosen=[r for r,o in zip(train,offsets) if abs(o-q)<=.004]
    fit=_robust_fit([r['k'] for r in chosen],[r['front']['time'] for r in chosen],period,phase+q,.010)
    if fit is None:raise UnconfirmedGrid('No stable independent multiband raw-front clock')
    a,p,inliers=fit
    chosen=[r for r in train if abs(r['front']['time']-(a+p*r['k']))<=.0045]
    fit=_robust_fit([r['k'] for r in chosen],[r['front']['time'] for r in chosen],p,a,.005)
    if fit is None:raise UnconfirmedGrid('Independent raw-front refit lacks support')
    a,p,inliers=fit
    fitted=[r for r,keep in zip(chosen,inliers) if keep]
    if (len(fitted)<max(24,.14*duration/nominal) or len({_zone(r['front']['time'],nominal) for r in fitted})<4 or
            max(r['front']['time'] for r in fitted)-min(r['front']['time'] for r in fitted)<.60*duration or abs(p/nominal-1)>.012):
        raise UnconfirmedGrid('Independent multiband raw fit is not distributed or tempo association is ambiguous')
    direct=[r for r in train if abs(r['front']['time']-(a+p*r['k']))<=.003]
    return float(a),float(p),fitted,direct,len(train)


def _band_fit(direct,a,p,duration,nominal,name):
    from .native_onset_grid import ANALYSIS_RATE,UnconfirmedGrid,_robust_fit,_zone
    if len(direct)<16:raise UnconfirmedGrid(f'Insufficient independent {name} training observations')
    times=[r['front'][name]['onset']/ANALYSIS_RATE for r in direct];ks=[r['k'] for r in direct]
    off=float(np.median(np.asarray(times)-np.asarray([r['front']['time'] for r in direct])))
    fit=_robust_fit(ks,times,p,a+off,.010)
    if fit is None:raise UnconfirmedGrid(f'No independently recurring {name} front line')
    ba,bp,keep=fit;inliers=[r for r,k in zip(direct,keep) if k]
    drift=abs(bp-p)*max(1,duration/nominal)
    if len(inliers)<max(16,.65*len(direct)) or len({_zone(r['front']['time'],nominal) for r in inliers})<4 or drift>.008:
        raise UnconfirmedGrid(f'Independent {name} front line does not agree with the causal raw clock')
    return float(ba),float(bp),len(inliers),float(drift),off


def _veto_competing(rows,a,p,nominal,direct,original_beats):
    from .native_onset_grid import UnconfirmedGrid,_nearest,_zone
    if not original_beats:return
    alternates=[]
    for r in rows:
        for x in [r['front'],*r['alternates']]:
            d=x['time']-(a+p*r['k'])
            # Near-linear same-event lead/body variations are not alternate
            # clocks. Distinct second families must have a plausible original
            # quarter association, not merely be a repeated offbeat.
            if not .020<=abs(d)<=.125*p:continue
            q=_nearest(original_beats,x['time'])
            if abs(original_beats[q]-x['time'])>.125*p:continue
            # The retained strongest candidate is already independently
            # eligible. Alternate rows must themselves retain bright+raw.
            held=bool(r['holdout'] or _held_near(x['time'],nominal,.020))
            alternates.append((d,r['k'],held,x['time']))
    if not alternates:return
    train=[x for x in alternates if not x[2]];hold=[x for x in alternates if x[2]]
    primary_hold=sum(r['holdout'] and abs(r['front']['time']-(a+p*r['k']))<=.003 for r in rows)
    for centre in np.arange(-.125*p,.125*p+.0001,.001):
        if abs(centre)<.020:continue
        tr=[x for x in train if abs(x[0]-centre)<=.004];he=[x for x in hold if abs(x[0]-centre)<=.004]
        if (len({x[1] for x in tr})>=max(16,.55*len(direct)) and len({x[1] for x in he})>=max(8,.50*primary_hold) and
                len({_zone(x[3],nominal) for x in tr})>=3 and len({_zone(x[3],nominal) for x in he})>=2):
            raise UnconfirmedGrid('Two independently recurring multiband causal phase families remain metrically ambiguous')


def _held_near(t,nominal,margin):
    from .native_onset_grid import _held
    return any(_held(t+d,nominal) for d in (-margin,0.,margin))


def _structural_features(mono,times,begin,end):
    from .native_onset_grid import ANALYSIS_RATE
    ar=ANALYSIS_RATE;freq=np.fft.rfftfreq(8192,1/ar);bands=[(35,80),(80,160),(160,320),(320,620),(620,1250),(1250,2500),(2500,5000)]
    masks=[(freq>=a)&(freq<b) for a,b in bands];use=(freq>=100)&(freq<2000);pitch=np.rint(69+12*np.log2(freq[use]/440)).astype(int)%12
    energy=[];chroma=[]
    for t in times:
        lo=max(0,round((t+begin)*ar));hi=min(len(mono),round((t+end)*ar));x=mono[lo:hi]
        if len(x)<1000:x=np.pad(x,(0,1000-len(x)))
        spec=abs(np.fft.rfft(x*np.hanning(len(x)),n=8192))**2
        energy.append([math.log(max(1e-10,float(np.mean(spec[m])))) for m in masks])
        c=np.zeros(12);np.add.at(c,pitch,spec[use]**.45);c/=max(float(c.sum()),1e-12);chroma.append(c)
    en=np.asarray(energy);med=np.median(en,axis=0);en=(en-med)/np.maximum(np.median(abs(en-med),axis=0),.25)
    return np.hstack((en,np.asarray(chroma)*5.))


def _multiscale_meter(mono,times,period,old_downbeats,prior_reason,*,beats_per_bar=4):
    """Use phrase-scale spectral changes, not strongest individual percussion.

    A loud pickup can dominate one-quarter energy change just before a bar.
    The separate predeclared four/eight-quarter tests below must agree with
    the existing accepted model meter, and do not use model data to form
    spectral features or locate the independent boundaries.
    """
    from .native_onset_grid import UnconfirmedGrid,_nearest
    m=beats_per_bar
    if type(m) is not int or m not in (3,4):
        raise UnconfirmedGrid('Unsupported source meter')
    votes=[0]*m
    for t in old_downbeats:
        i=_nearest(times,t)
        if abs(times[i]-t)<=.125*period:votes[i%m]+=1
    phase=int(np.argmax(votes));n=sum(votes)
    if n<12 or votes[phase]<.80*n:raise UnconfirmedGrid('Multiband clock lacks a consistent existing model downbeat association')
    tests=[]
    for begin,end in ((-.050,.050),(.010,.080)):
        f=_structural_features(mono,times,begin,end)
        for width in (m,2*m):
            score=np.zeros(len(times))
            for i in range(width,len(times)-width):
                score[i]=np.linalg.norm(np.mean(f[i:i+width],axis=0)-np.mean(f[i-width:i],axis=0))
            peaks,_=find_peaks(score,distance=m)
            if len(peaks)<12:continue
            selected=[int(i) for i in peaks if score[i]>=np.percentile(score[peaks],80) and score[i]>1e-6]
            scores=[sum(float(score[i]) for i in selected if i%m==j) for j in range(m)]
            counts=[sum(i%m==j for i in selected) for j in range(m)];winner=int(np.argmax(scores));other=max(scores[j] for j in range(m) if j!=winner)
            agrees=bool(winner==phase and counts[phase]>=3 and len({i//(4*m) for i in selected if i%m==phase})>=3 and scores[phase]>=1.08*other)
            tests.append({'source_feature_window_seconds':[begin,end],'contrast_quarters_each_side':width,f'scores_mod{m}':scores,
                f'counts_mod{m}':counts,f'winning_phase_mod{m}':winner,'selected_boundary_indices':selected,'supports_existing_phase':agrees})
    good=[t for t in tests if t['supports_existing_phase']]
    if (len(good)<3 or len({t['contrast_quarters_each_side'] for t in good})!=2 or
            len({tuple(t['source_feature_window_seconds']) for t in good})!=2):
        raise UnconfirmedGrid('Independent multiscale source structure does not establish existing bar phase on corrected quarter lattice')
    return {f'phase_mod{m}':phase,'old_model_downbeat_phase_votes':votes,'single_quarter_structure_refusal':str(prior_reason),
        'multiscale_source_structure_tests':tests,'agreement_basis':'existing model phase plus independent multiscale source spectral/chroma boundaries; not human bar verification'}


def review_multiband(base,native,mono,views,sr,nominal,duration,original_beats,original_downbeats,low_ref,low_error):
    from .native_onset_grid import (SCHEMA,CONFIRMED,CLOCK_TOLERANCE_SECONDS,REFERENCE_RATE,REFERENCE_BAND,REFERENCE_PRE,
        REFERENCE_FULL_POST,REFERENCE_INITIAL_POST,REFERENCE_MIN_CORRELATION,REFERENCE_MIN_MARGIN,REFERENCE_INITIAL_MIN_MARGIN,
        ANALYSIS_RATE,UnconfirmedGrid,_coarse_events,_fold,_held,_zone,_summary,_nearest,_meter_evidence,_training_percentile,
        evidence_binding,_plain)
    seeds=[];refusals={}
    for name in ('upper','bright'):
        try:
            events,_=_coarse_events(views[name][1],nominal)
            # The seed itself is not a timing observation, but exclude any
            # training seed that could belong to a withheld physical event.
            events=[x for x in events if not _held_near(x[0],nominal,.115)]
            co,p,phase=_fold(events,nominal,duration)
            seeds.append((float(co),name,float(p),float(phase)))
        except UnconfirmedGrid as exc:refusals[name]=str(exc)
    if not seeds:raise UnconfirmedGrid('No independent multiband periodic search seed after low-body phase refusal')
    seed=max(seeds,key=lambda x:(x[0],x[1]=='upper'));coherence,seed_name,p0,phase0=seed
    rows=_rows(native,sr,views,p0,phase0,duration,nominal)
    a,p,fitted,direct,ntraining=_fit(rows,p0,phase0,nominal,duration)
    upper_a,upper_p,upper_n,upper_drift,upper_offset=_band_fit(direct,a,p,duration,nominal,'upper')
    bright_a,bright_p,bright_n,bright_drift,bright_offset=_band_fit(direct,a,p,duration,nominal,'bright')
    _veto_competing(rows,a,p,nominal,direct,original_beats)
    first=math.ceil(-a/p);last=math.floor((duration-1/sr-a)/p);ks=list(range(first,last+1));samples=[round((a+p*k)*sr) for k in ks]
    times=[s/sr for s in samples]
    if len(samples)<64 or any(b<=a for a,b in zip(samples,samples[1:])):raise UnconfirmedGrid('Invalid corrected multiband sample lattice')
    by={r['k']:r for r in rows};observations=[];body_offsets=[];body_zones=set()
    body_ref=_training_percentile(views['low'][0],80,nominal)
    for i,k in enumerate(ks):
        t=times[i];row=by.get(k);front=row['front'] if row else None
        raw=front['raw'] if front else {};sample=raw.get('raw_onset_sample');off=sample/sr-t if sample is not None else None
        upper_ok=bool(front and abs(front['upper']['onset']/ANALYSIS_RATE-(upper_a+upper_p*k))<=.008)
        bright_ok=bool(front and abs(front['bright']['onset']/ANALYSIS_RATE-(bright_a+bright_p*k))<=.008)
        primary=bool(upper_ok and bright_ok and off is not None and abs(off)<=.006)
        body=_body(views,front['time'],sr,low_ref,body_ref) if front else None
        if body and primary:
            body_offsets.append(body['peak_seconds']-front['upper']['onset']/ANALYSIS_RATE);body_zones.add(_zone(t,nominal))
        alternates=[]
        if row:
            for x in row['alternates']:
                alt=x['raw']['raw_onset_sample'];alternates.append({'raw_front_sample':alt,'raw_front_offset_seconds':alt/sr-t,
                    'upper_onset_seconds':x['upper']['onset']/ANALYSIS_RATE,'bright_onset_seconds':x['bright']['onset']/ANALYSIS_RATE})
        observations.append({'beat_index':i,'grid_sample':samples[i],'raw_front_sample':sample,'raw_front_offset_seconds':off,
            'filtered_front_sample':raw.get('filtered_onset_sample'),'raw_causal_peak_sample':raw.get('raw_peak_sample'),
            'low_body_sample':body['body_sample'] if body else None,'low_eligible':bool(body),'bright_support':bright_ok,
            'upper_front_support':upper_ok,'upper_novelty_onset_seconds':front['upper']['onset']/ANALYSIS_RATE if front else None,
            'bright_novelty_onset_seconds':front['bright']['onset']/ANALYSIS_RATE if front else None,
            'low_peak_sample':body['peak_sample'] if body else None,'low_peak_is_clock_anchor':False,
            'alternative_raw_fronts':alternates,'source_primary_observed':primary,
            'source_primary_within_3ms':bool(primary and abs(off)<=CLOCK_TOLERANCE_SECONDS),
            'holdout':bool(_held(t,nominal) or (row and row['holdout'])),
            'status':'independent_upper_bright_raw_causal_primary' if primary else 'inferred_quarter_or_ambiguous_source_event'})
    supported=[r for r in observations if r['source_primary_observed']];ok=[r for r in supported if r['source_primary_within_3ms']]
    h=[r for r in observations if r['holdout']];h_ok=[r for r in h if r['source_primary_within_3ms']];h_supported=[r for r in h if r['source_primary_observed']]
    h_zones={_zone(times[r['beat_index']],nominal) for r in h_ok};all_zones={_zone(times[r['beat_index']],nominal) for r in ok}
    thirds=[sum(j==min(2,int(3*times[r['beat_index']]/duration)) for r in ok) for j in range(3)]
    if (len(ok)<max(24,.20*len(samples)) or len(h_ok)<max(12,.15*len(h)) or len(h_zones)<3 or len(all_zones)<4 or min(thirds)<4 or
            len(ok)<.75*len(supported) or len(h_ok)<.75*len(h_supported)):
        raise UnconfirmedGrid('Distributed withheld multiband causal front support is insufficient for a global constant lattice')
    # The low body is not a phase gate. Actual independent body observations
    # are retained separately; their absence or timing variance never creates
    # an invented onset. A modest amount of distributed body evidence helps
    # exclude a high-hat-only clock from being asserted as primary kick timing.
    if len(body_offsets)<12 or len(body_zones)<3:
        raise UnconfirmedGrid('Insufficient independent low-body association to distinguish primary multiband fronts from unrelated high percussion')
    mapped=Counter();off_model=0
    for t in original_beats:
        i=_nearest(times,t)
        if abs(times[i]-t)<=.125*p:mapped[i]+=1
        else:off_model+=1
    if len(mapped)<.65*len(samples) or sum(mapped.values())<.75*len(original_beats):
        raise UnconfirmedGrid('Multiband quarter association ambiguous or octave disagreement with source model')
    m=base.get('beats_per_bar',4)
    try:meter=_meter_evidence(mono,times,p,original_downbeats,beats_per_bar=m)
    except UnconfirmedGrid as exc:meter=_multiscale_meter(mono,times,p,original_downbeats,exc,beats_per_bar=m)
    indices=list(range(meter[f'phase_mod{m}'],len(samples),m))
    result={**base,'method':'independent upper/bright source search; original-rate causal raw-front clock; separate low-body evidence; withheld distributed validation',
        'status':CONFIRMED,'corrected_beat_samples':samples,'corrected_beats_seconds':times,'downbeat_indices':indices,'corrected_bpm':60/p,
        'source_clock_period_seconds':p,'causal_clock_intercept_seconds':a,'observations':observations,'meter_evidence':meter,
        'clock_evidence':{'method':METHOD,'previous_low_clock_refusal':str(low_error),'periodic_seed_band':seed_name,'periodic_seed_coherence':coherence,
            'periodic_seed_candidates':[{'band':n,'coherence':c,'period_seconds':q,'phase_seconds':z} for c,n,q,z in seeds],
            'periodic_seed_refusals':refusals,'low_coherence':None,'low_period_seconds':None,'upper_period_seconds':upper_p,
            'bright_period_seconds':bright_p,'raw_period_seconds':p,'upper_fit_inliers':upper_n,'bright_fit_inliers':bright_n,
            'raw_fit_inliers':len(fitted),'raw_training_observations':ntraining,'raw_direct_training_within_3ms':len(direct),
            'raw_training_time_span_seconds':max(r['front']['time'] for r in fitted)-min(r['front']['time'] for r in fitted),
            'upper_minus_raw_offset_seconds':upper_offset,'bright_minus_raw_offset_seconds':bright_offset,
            'low_body_is_clock_evidence':False,'low_body_observation_count':len(body_offsets),
            'low_peak_minus_upper_phase_seconds':float(np.median(body_offsets)) if body_offsets else None,
            'low_peak_minus_upper_offset_seconds':_summary(body_offsets),'maximum_independent_accumulated_drift_seconds':max(upper_drift,bright_drift)},
        'coverage':{'quarters':len(samples),'supported_source_primaries':len(supported),'supported_within_3ms':len(ok),
            'supported_outside_3ms':len(supported)-len(ok),'heldout_quarters':len(h),'heldout_supported':len(h_supported),
            'heldout_supported_within_3ms':len(h_ok),'heldout_supported_zones':sorted(h_zones),'all_supported_zones':sorted(all_zones),
            'supported_within_3ms_by_source_third':thirds,'supported_offset_seconds':_summary([r['raw_front_offset_seconds'] for r in supported]),
            'heldout_offset_seconds':_summary([r['raw_front_offset_seconds'] for r in h_supported])},
        'model_mapping':{'near_quarter_events':sum(mapped.values()),'unique_mapped_quarters':len(mapped),
            'duplicate_near_quarter_events':sum(v-1 for v in mapped.values()),'off_quarter_events':off_model},
        'source_timing_tolerance_seconds':CLOCK_TOLERANCE_SECONDS,'all_inferred_quarters_are_not_observations':True,
        'reference_convention':{'rate':REFERENCE_RATE,'band_hz':list(REFERENCE_BAND),'pre_samples':REFERENCE_PRE,
            'full_post_samples':REFERENCE_FULL_POST,'initial_post_samples':REFERENCE_INITIAL_POST,'min_correlation':REFERENCE_MIN_CORRELATION,
            'min_margin':REFERENCE_MIN_MARGIN,'initial_min_margin':REFERENCE_INITIAL_MIN_MARGIN}}
    result['binding_sha256']=evidence_binding(result)
    return _plain(result)
