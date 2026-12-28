"""Conservative native quarter-clock identification from causal kick fronts.

Source timing and waveform recognition have one explicit reference convention.
The physical anchor is a repeated native raw-wave rise measured before delayed
low body energy. The causal band template is an identity check at that anchor,
not an opportunity for source/deck/overlap to select a new attack family.
"""
from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess

import numpy as np
from scipy.signal import butter, correlate, find_peaks, resample_poly, sosfilt, sosfiltfilt
from scipy.ndimage import uniform_filter1d

SCHEMA='superdj-native-onset-grid-v1'
CONFIRMED='confirmed_constant_phase_source_clock'
ANALYSIS_RATE=12000
REFERENCE_RATE=8000
REFERENCE_BAND=(180,1200)
REFERENCE_PRE=96
REFERENCE_FULL_POST=360
REFERENCE_INITIAL_POST=96
REFERENCE_SEARCH=280
REFERENCE_MIN_CORRELATION=.90
REFERENCE_MIN_MARGIN=.02
REFERENCE_INITIAL_MIN_MARGIN=.05
CLOCK_TOLERANCE_SECONDS=.003


class UnconfirmedGrid(ValueError):
    """Evidence does not support a new constant-phase source lattice."""


def _plain(value):
    if isinstance(value,dict):return {str(k):_plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [_plain(v) for v in value]
    if isinstance(value,np.ndarray):return _plain(value.tolist())
    if isinstance(value,np.generic):return _plain(value.item())
    if isinstance(value,float) and not math.isfinite(value):raise ValueError('Nonfinite native source evidence')
    return value


def _digest(value):return hashlib.sha256(json.dumps(_plain(value),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _nearest(points,value):
    p=bisect_left(points,value)
    return min((x for x in (p-1,p) if 0<=x<len(points)),key=lambda i:(abs(points[i]-value),i))


def _summary(values):
    x=np.asarray(values,dtype=float)
    if not len(x):return None
    return dict(count=len(x),minimum=float(x.min()),median=float(np.median(x)),maximum=float(x.max()),
        p05=float(np.percentile(x,5)),p95=float(np.percentile(x,95)),mad=float(np.median(abs(x-np.median(x)))))


def _mono(audio):
    x=np.asarray(audio,dtype=np.float32)
    if x.ndim==2:return x.mean(axis=1,dtype=np.float32)
    if x.ndim==1:return x
    raise ValueError('Native source must be mono or sample-by-channel PCM')


def causal_reference_band(audio,sample_rate,band=REFERENCE_BAND):
    """Canonical waveform identity signal, causal filter after fixed resample.

    Its filter response may lag the physical raw rise. The reference is always
    cut at the separately observed raw anchor; the same response is measured
    on the actual prepared/rendered signal, so fixed filter delay cancels.
    """
    from .derived_audio import derived
    def calculate():
        divisor=math.gcd(int(sample_rate),REFERENCE_RATE)
        mono=resample_poly(_mono(audio),REFERENCE_RATE//divisor,int(sample_rate)//divisor)
        return sosfilt(butter(3,tuple(band),btype='bandpass',fs=REFERENCE_RATE,output='sos'),mono)
    return derived('causal_native_front_identity_v1',audio,(int(sample_rate),tuple(band),SCHEMA),calculate)


def reference_templates(band_signal,centres,kind='full'):
    """Templates centered on the *existing measured event*, not a new peak."""
    if kind not in ('full','initial'):raise ValueError('Unknown canonical reference context')
    post=REFERENCE_FULL_POST if kind=='full' else REFERENCE_INITIAL_POST
    out=[];valid=[]
    for i,centre in enumerate(centres):
        c=round(float(centre)*REFERENCE_RATE)
        if c<REFERENCE_PRE or c+post>len(band_signal):continue
        out.append(band_signal[c-REFERENCE_PRE:c+post]);valid.append(i)
    return np.asarray(out,dtype=np.float32).reshape(-1,REFERENCE_PRE+post),valid


def match_reference_templates(audio,sample_rate,centres,templates,band=REFERENCE_BAND,
                              minimum_correlation=REFERENCE_MIN_CORRELATION,minimum_margin=REFERENCE_MIN_MARGIN):
    """Same measured causal reference in actual PCM; strict unique peak.

    Compatible with existing stock event-row shape, but uses the single
    canonical causal waveform transform. `time` remains in the caller's
    supplied local time coordinates. No new onset candidates are selected.
    """
    if len(centres)!=len(templates):raise ValueError('Canonical event/template counts differ')
    if not len(centres):return []
    if not 0<minimum_correlation<=1 or not 0<minimum_margin<=1:raise ValueError('Invalid native reference threshold')
    signal=causal_reference_band(audio,sample_rate,band);rate=REFERENCE_RATE;search=REFERENCE_SEARCH;rows=[]
    for i,(centre,template) in enumerate(zip(centres,templates)):
        centre=float(centre);t=np.asarray(template,dtype=float);post=len(t)-REFERENCE_PRE
        if post not in (REFERENCE_INITIAL_POST,REFERENCE_FULL_POST):raise ValueError('Canonical reference context differs')
        target=round(centre*rate);first=target-REFERENCE_PRE-search;last=target+post+search
        if first<0 or last>len(signal):rows.append(dict(index=i,time=centre,eligible=False));continue
        seg=signal[first:last];cross=correlate(seg,t,mode='valid',method='direct')
        cs=np.r_[0.,np.cumsum(np.square(seg,dtype=float),dtype=float)];power=cs[len(t):]-cs[:-len(t)]
        scores=cross/np.sqrt(np.maximum(power*float(np.sum(t*t)),1e-30));p=int(np.argmax(scores));outside=abs(np.arange(len(scores))-p)>24
        score=float(np.clip(scores[p],-1,1));margin=float(scores[p]-np.max(scores[outside])) if outside.any() else 0.
        rows.append(dict(index=i,time=(target+p-search)/rate,eligible=bool(score>=minimum_correlation and margin>=minimum_margin and 2<p<len(scores)-3),
            template_correlation=score,alternative_peak_margin=margin))
    return rows


def _shift(x,n):
    y=np.empty_like(x);y[:n]=0;y[n:]=x[:-n];return y


def _views(mono):
    out={};rate=ANALYSIS_RATE
    for name,bands,win,lag in [('low',(35,180),.008,.012),('upper',(180,1200),.002,.008),('bright',(650,3600),.0015,.006)]:
        sos=butter(3,bands,btype='bandpass',fs=rate,output='sos').astype(np.float32)
        y=sosfiltfilt(sos,mono).astype(np.float32,copy=False)
        energy=uniform_filter1d(y*y,max(1,round(win*rate)));novelty=np.maximum(energy-_shift(energy,max(1,round(lag*rate))),0)
        out[name]=(energy,novelty)
    return out


def _zone(t,nominal):return int(math.floor(max(0,t)/(16*nominal)))
def _held(t,nominal):return _zone(t,nominal)%4==3


def _training_percentile(x,p,nominal):
    stride=16*nominal*ANALYSIS_RATE;pieces=[]
    for z in range(math.ceil(len(x)/stride)):
        if z%4!=3:pieces.append(x[round(z*stride):min(len(x),round((z+1)*stride))])
    return float(np.percentile(np.concatenate(pieces),p))


def _coarse_events(novelty,nominal):
    ar=ANALYSIS_RATE;peaks,_=find_peaks(novelty,distance=round(nominal*.36*ar))
    training=np.array([p for p in peaks if not _held(p/ar,nominal)],dtype=int)
    if not len(training):raise UnconfirmedGrid('No observed low-body onset training events')
    ref=float(np.percentile(novelty[training],75))
    if ref<=1e-12:raise UnconfirmedGrid('No meaningful low-body onset evidence')
    result=[]
    for p in peaks[novelty[peaks]>=.13*ref]:
        lo=max(0,p-round(.08*ar));hi=min(len(novelty),p+round(.08*ar));prom=float(novelty[p]/max(float(np.percentile(novelty[lo:hi],75)),1e-20))
        if prom>=3:result.append((p/ar,min(1.,math.sqrt(float(novelty[p]/ref)))))
    return result,ref


def _fold(events,nominal,duration):
    train=[x for x in events if not _held(x[0],nominal)]
    if len(train)<16:raise UnconfirmedGrid('Too few periodic training observations')
    t,w=np.asarray(train,dtype=float).T;radius=min(.006,nominal*.008);step=min(.000004,max(.000001,.0015/max(duration/nominal,1)))
    periods=np.linspace(nominal-radius,nominal+radius,min(4001,math.ceil(2*radius/step)+1))
    best=None
    for p in periods:
        z=np.sum(w*np.exp(2j*np.pi*t/p))/np.sum(w);candidate=(float(abs(z)),float(p),float(np.angle(z)/(2*np.pi)*p%p))
        if best is None or candidate[0]>best[0]:best=candidate
    if best[0]<.35:raise UnconfirmedGrid('No sufficiently coherent independent periodic low-body phase')
    return best


def _onset(novelty,peak,lo,rate,fraction=.20):
    p=int(peak);limit=max(int(lo),p-round(.018*rate));floor=float(novelty[p])*fraction
    while p>limit and float(novelty[p-1])>=floor:p-=1
    return p


def _robust_fit(indices,times,period,phase,tol):
    i=np.asarray(indices,dtype=float);t=np.asarray(times,dtype=float);keep=abs(t-(phase+period*i))<=tol
    if keep.sum()<12:return None
    for _ in range(5):
        p,a=np.polyfit(i[keep],t[keep],1);e=t-(a+p*i);med=float(np.median(e[keep]));mad=float(np.median(abs(e[keep]-med)))
        nextkeep=abs(e-med)<=max(.0025,min(tol,max(.004,4*mad)))
        if nextkeep.sum()<12 or np.array_equal(nextkeep,keep):break
        keep=nextkeep
    p,a=np.polyfit(i[keep],t[keep],1)
    return float(a),float(p),keep


def _pulse_rows(views,period,phase,duration,low_ref,nominal):
    ar=ANALYSIS_RATE;low=views['low'][1];le=views['low'][0];upper=views['upper'][1];bright=views['bright'][1]
    bodyref=_training_percentile(le,80,nominal);upperref=_training_percentile(upper,98,nominal);brightref=_training_percentile(bright,98,nominal)
    if bodyref<=1e-12 or upperref<=1e-12:raise UnconfirmedGrid('Native low or upper attack view unavailable')
    rows=[]
    for k in range(math.ceil(-phase/period),math.ceil((duration-phase)/period)):
        center=phase+k*period;c=round(center*ar);lo=max(0,c-round(.070*ar));hi=min(len(low),c+round(.070*ar))
        if hi-lo<24:continue
        p=lo+int(np.argmax(low[lo:hi]));value=float(low[p]);prom=value/max(float(np.percentile(low[lo:hi],75)),1e-20);la=_onset(low,p,lo,ar)
        ba=max(0,la);bb=min(len(le),p+round(.058*ar));body=ba+int(np.argmax(le[ba:bb])) if bb>ba else p
        eligible=bool(value>=.12*low_ref and prom>=4 and float(le[body])>=.06*bodyref and lo+3<p<hi-3)
        ua=max(0,p-round(.100*ar));ub=min(len(upper),p+round(.025*ar));candidates=[]
        if ub-ua>=24:
            peaks,_=find_peaks(upper[ua:ub],distance=round(.003*ar));baseline=max(float(np.percentile(upper[ua:ub],75)),1e-20)
            for pp in peaks:
                q=ua+int(pp);v=float(upper[q]);prominence=v/baseline
                if v<.15*upperref or prominence<3:continue
                a=_onset(upper,q,ua,ar);fa=max(0,a-round(.010*ar));fb=min(len(bright),a+round(.014*ar))
                if fb-fa<8:continue
                f=fa+int(np.argmax(bright[fa:fb]));fa2=_onset(bright,f,fa,ar);fpr=float(bright[f]/max(float(np.percentile(bright[fa:fb],75)),1e-20))
                candidates.append(dict(onset=a,strength=v,bright_support=bool(float(bright[f])>=.12*brightref and fpr>=2.5 and abs(fa2-a)<=.011*ar)))
        candidates.sort(key=lambda x:x['strength'],reverse=True)
        rows.append(dict(k=k,holdout=_held(center,nominal),low_peak=p,low_onset=la,low_body=body,low_strength=value,low_eligible=eligible,upper=candidates[:8]))
    return rows


def _learn_upper(rows,low_a,low_p):
    ar=ANALYSIS_RATE;train=[x for x in rows if x['low_eligible'] and not x['holdout']];scores=[]
    for delta in np.arange(-.100,.0351,.001):
        chosen=[]
        for row in train:
            target=low_a+low_p*row['k']+delta
            options=[x for x in row['upper'] if abs(x['onset']/ar-target)<=.0055]
            if options:chosen.append((row,min(options,key=lambda x:(abs(x['onset']/ar-target),not x['bright_support'],-x['strength']))))
        scores.append((len(chosen)+.20*sum(c['bright_support'] for _,c in chosen),float(delta),chosen))
    best=max(scores,key=lambda x:x[0]);near=[x for x in scores if x[0]>=.94*best[0] and len(x[2])>=max(12,.25*len(train))]
    earliest=min(x[1] for x in near) if near else best[1];winner=max((x for x in scores if abs(x[1]-earliest)<=.008),key=lambda x:x[0])
    if len(winner[2])<max(12,.20*len(train)):raise UnconfirmedGrid('No recurring upper-front family paired with low body')
    fit=_robust_fit([r['k'] for r,c in winner[2]],[c['onset']/ar for r,c in winner[2]],low_p,low_a+winner[1],.008)
    if fit is None:raise UnconfirmedGrid('No stable independent upper-front phase')
    a,p,inliers=fit;return a,p,int(sum(inliers)),len(winner[2])


def causal_raw_front(mono_native,sr,coarse_seconds):
    """Physical raw rise at original decoded source sample rate.

    The upper-band detector only proposes a local window. Final timestamp is
    the first significant increase of trailing first-difference energy, with
    no future samples in that envelope and <0.6ms support delay.
    """
    center=round(coarse_seconds*sr);a=max(0,center-round(.070*sr));b=min(len(mono_native),center+round(.070*sr))
    if b-a<max(128,round(.022*sr)):return None
    x=mono_native[a:b];sos=butter(3,REFERENCE_BAND,btype='bandpass',fs=sr,output='sos').astype(np.float32)
    y=sosfiltfilt(sos,x);energy=uniform_filter1d(y*y,max(1,round(.002*sr)));nov=np.maximum(energy-_shift(energy,max(1,round(.008*sr))),0)
    lo=max(0,center-a-round(.003*sr));hi=min(len(y),center-a+round(.014*sr))
    if hi-lo<8:return None
    p=lo+int(np.argmax(nov[lo:hi]));on=_onset(nov,p,0,sr)
    if abs(a+on-center)>round(.010*sr):return None
    filtered=int(a+on);d=np.diff(x,prepend=x[0]);sq=d*d;h=max(1,round(.00055*sr));cs=np.r_[0.,np.cumsum(sq,dtype=np.float64)];ix=np.arange(len(sq))+1
    trailing=(cs[ix]-cs[np.maximum(0,ix-h)])/np.minimum(ix,h);raw=np.maximum(trailing-_shift(trailing,max(1,round(.003*sr))),0)
    f=filtered-a;lo=max(1,f-round(.003*sr));hi=min(len(raw),f+round(.016*sr));prior=raw[max(0,f-round(.035*sr)):max(1,f-round(.006*sr))]
    if hi-lo<10 or not len(prior):return {'filtered_onset_sample':filtered,'raw_onset_sample':None}
    maxima,_=find_peaks(raw[lo:hi],distance=max(2,round(.0005*sr)));maxima=maxima+lo
    if not len(maxima):return {'filtered_onset_sample':filtered,'raw_onset_sample':None}
    ceiling=float(np.max(raw[maxima]));base=float(np.percentile(prior,90));threshold=max(1e-14,.28*ceiling,3.*base)
    viable=[int(p) for p in maxima if raw[p]>=threshold]
    if not viable:return {'filtered_onset_sample':filtered,'raw_onset_sample':None}
    p=viable[0];on=p;floor=max(1e-14,.20*float(raw[p]),1.5*base)
    while on>max(1,p-round(.005*sr)) and float(raw[on-1])>=floor:on-=1
    return {'filtered_onset_sample':filtered,'raw_onset_sample':int(a+on),'raw_peak_sample':int(a+p),'causal_trailing_window_samples':h}


def _meter_evidence(mono,lattice,nominal,old_downbeats,*,beats_per_bar=4):
    # Keep bar phase distinct from per-kick phase. Require model phase
    # agreement, plus actual structural changes in source PCM. Dense fills
    # may win many local changes before a major phrase; also inspect phase16.
    m=beats_per_bar
    if type(m) is not int or m not in (3,4):
        raise UnconfirmedGrid('Supported source meters are three and four quarters')
    phrase=4*m
    ar=ANALYSIS_RATE;votes=[0]*m;near_count=0
    for time in old_downbeats:
        j=_nearest(lattice,time)
        if abs(lattice[j]-time)<=.125*nominal:votes[j%m]+=1;near_count+=1
    if near_count<8:raise UnconfirmedGrid('Not enough old actual downbeats to establish meter separately')
    phase=int(np.argmax(votes))
    if votes[phase]<.80*near_count:raise UnconfirmedGrid('Old downbeat phase is not sufficiently coherent on new quarter lattice')
    energy=[];chroma=[];freq=np.fft.rfftfreq(8192,1/ar);bands=[(35,80),(80,160),(160,320),(320,620),(620,1250),(1250,2500),(2500,5000)]
    masks=[(freq>=a)&(freq<b) for a,b in bands];use=(freq>=100)&(freq<2000);pitch=np.rint(69+12*np.log2(freq[use]/440)).astype(int)%12
    for t in lattice:
        a=max(0,round((t+.055)*ar));b=min(len(mono),round((t+nominal-.025)*ar));x=mono[a:b]
        if len(x)<1000:x=np.pad(x,(0,1000-len(x)))
        spec=abs(np.fft.rfft(x*np.hanning(len(x)),n=8192))**2;energy.append([math.log(max(1e-10,float(np.mean(spec[m])))) for m in masks])
        c=np.zeros(12);np.add.at(c,pitch,spec[use]**.45);c/=max(float(c.sum()),1e-12);chroma.append(c)
    en=np.asarray(energy);ch=np.asarray(chroma);med=np.median(en,axis=0);en=(en-med)/np.maximum(np.median(abs(en-med),axis=0),.25)
    s=np.zeros(len(lattice))
    for i in range(1,len(lattice)-1):s[i]=np.linalg.norm(en[i]-en[i-1])/math.sqrt(en.shape[1])+5*np.linalg.norm(ch[i]-ch[i-1])
    peaks,_=find_peaks(s,distance=m+1)
    if len(peaks)<3:raise UnconfirmedGrid('No independent source structural metrical evidence')
    selected=[int(i) for i in peaks if s[i]>=np.percentile(s[peaks],70)]
    def structure(width):
        scores=[sum(float(s[i]) for i in selected if i%width==j) for j in range(width)]
        counts=[sum(i%width==j for i in selected) for j in range(width)]
        return scores,counts,int(np.argmax(scores))
    bar_scores,bar_counts,local=structure(m)
    phrase_scores,phrase_counts,major=structure(phrase)
    agrees=(local==phase and bar_counts[phase]>=3) or (major%m==phase and phrase_counts[major]>=3)
    if not agrees:raise UnconfirmedGrid('Independent source structure does not establish model bar phase on corrected quarter lattice')
    return {f'phase_mod{m}':phase,'old_model_downbeat_phase_votes':votes,
        f'source_structural_scores_mod{m}':bar_scores,f'source_structural_scores_mod{phrase}':phrase_scores,
        f'source_structural_counts_mod{m}':bar_counts,f'source_structural_counts_mod{phrase}':phrase_counts,'source_structural_boundary_indices':selected,
        'agreement_basis':'model phase plus independent source spectral/chroma structural boundaries; not human bar verification'}


def review_source(audio,sample_rate,beats,downbeats,bpm,*,source_sha256,model_meter_accepted=True,beats_per_bar=4):
    """Attempt one bounded constant-clock review; ambiguity leaves original grid.

    This function never invents primary events at inferred quarter positions.
    The held-out 16-quarter time zones cannot train the fitted clock.
    """
    original_beats=[float(x) for x in beats];original_down=[float(x) for x in downbeats];sr=int(sample_rate)
    base={'schema':SCHEMA,'source_sha256':source_sha256,'source_sample_rate':sr,'source_frames':len(audio),
          'status':'unconfirmed','auto_applied':False,'original_model_beat_count':len(original_beats),'original_model_downbeat_count':len(original_down),
          'method':'independent source low/upper families; native causal raw-rise phase; withheld distributed validation'}
    try:
        if (not model_meter_accepted or type(beats_per_bar) is not int or beats_per_bar not in (3,4)
                or bpm is None or not 55<=float(bpm)<=220 or len(original_beats)<64 or len(original_down)<12 or sr<8000):
            raise UnconfirmedGrid('Unsupported meter, tempo, rate or insufficient full-record source observations')
        if beats_per_bar==3:
            base['beats_per_bar']=3
        if any(b<=a for a,b in zip(original_beats,original_beats[1:])):raise UnconfirmedGrid('Original model beat array invalid')
        native=_mono(audio);duration=len(native)/sr;nominal=60/float(bpm)
        if duration/nominal>4096 or not np.isfinite(native).all():raise UnconfirmedGrid('Native review exceeds bounded source duration or has invalid PCM')
        divisor=math.gcd(sr,ANALYSIS_RATE);mono=resample_poly(native,ANALYSIS_RATE//divisor,sr//divisor).astype(np.float32,copy=False);views=_views(mono)
        low_ref=None
        try:
            coarse,low_ref=_coarse_events(views['low'][1],nominal);coherence,p0,phase0=_fold(coarse,nominal,duration)
        except UnconfirmedGrid as low_error:
            # A missing global bass-body phase is not proof of missing kick
            # fronts. The previous, already passing low-body route remains
            # exactly as it was; only its first source-clock refusal may enter
            # the additional independent causal multiband review.
            from .native_onset_multiband import review_multiband
            try:
                return review_multiband(base,native,mono,views,sr,nominal,duration,
                    original_beats,original_down,low_ref,low_error)
            except UnconfirmedGrid as fallback_error:
                return {**base,'reason':str(fallback_error),'multiband_fallback':{
                    'attempted':True,'previous_low_clock_refusal':str(low_error),
                    'accepted':False,'reason':str(fallback_error)}}
        rows=_pulse_rows(views,p0,phase0,duration,low_ref,nominal);train=[r for r in rows if r['low_eligible'] and not r['holdout']]
        lowfit=_robust_fit([r['k'] for r in train],[r['low_peak']/ANALYSIS_RATE for r in train],p0,phase0,.018)
        if lowfit is None:raise UnconfirmedGrid('No stable trained low-body clock')
        la,lp,lin=lowfit;ua,up,uin,upper_count=_learn_upper(rows,la,lp)
        if not .004<=la-ua<=.100:raise UnconfirmedGrid('No coherent earlier upper attack distinct from later low body')
        raw_train=[]
        for row in rows:
            k=row['k'];u=ua+up*k;loc=[c for c in row['upper'] if abs(c['onset']/ANALYSIS_RATE-u)<=.020]
            c=min(loc,key=lambda x:(abs(x['onset']/ANALYSIS_RATE-u),not x['bright_support'],-x['strength'])) if loc else None
            row['selected']=c;row['raw']=None
            if c is None:continue
            raw=causal_raw_front(native,sr,c['onset']/ANALYSIS_RATE);row['raw']=raw
            if raw and raw.get('raw_onset_sample') is not None and row['low_eligible'] and not row['holdout'] and abs(c['onset']/ANALYSIS_RATE-u)<=.008 and abs(row['low_peak']/ANALYSIS_RATE-(la+lp*k))<=.012:
                t=raw['raw_onset_sample']/sr;raw_train.append((k,t,t-u))
        if len(raw_train)<12:raise UnconfirmedGrid('No sufficient measured native causal front family')
        offsets=np.asarray([r[2] for r in raw_train]);best=max(((int(np.sum(abs(offsets-x)<=.0035)),float(x)) for x in np.arange(-.015,.026,.0005)),key=lambda v:v[0]);chosen=[r for r in raw_train if abs(r[2]-best[1])<=.0035]
        fit=_robust_fit([r[0] for r in chosen],[r[1] for r in chosen],up,ua+best[1],.005)
        if fit is None:raise UnconfirmedGrid('No stable raw causal front line')
        ra,rp,rin=fit
        count_max=max(1,int(duration/nominal));drifts=[abs(rp-lp)*count_max,abs(rp-up)*count_max]
        if max(drifts)>.008 or abs(rp/nominal-1)>.012:raise UnconfirmedGrid('Independent source clocks drift; possible variable tempo/mixed families')
        first=math.ceil(-ra/rp);last=math.floor((duration-1/sr-ra)/rp);ks=list(range(first,last+1));samples=[round((ra+rp*k)*sr) for k in ks]
        times=[s/sr for s in samples]
        if len(samples)<64 or any(b<=a for a,b in zip(samples,samples[1:])):raise UnconfirmedGrid('Invalid corrected source sample lattice')
        by={r['k']:r for r in rows};observations=[]
        for i,k in enumerate(ks):
            t=times[i];row=by.get(k,{});c=row.get('selected');raw=row.get('raw') or {};sample=raw.get('raw_onset_sample')
            offset=(sample/sr-t) if sample is not None else None
            low_delta=row['low_peak']/ANALYSIS_RATE-(la+lp*k) if 'low_peak' in row else None
            upper_ok=bool(c and abs(c['onset']/ANALYSIS_RATE-(ua+up*k))<=.008)
            two=bool(upper_ok and row.get('low_eligible') and low_delta is not None and abs(low_delta)<=.012 and offset is not None and abs(offset)<=.006)
            observations.append({'beat_index':i,'grid_sample':samples[i],'raw_front_sample':sample,'raw_front_offset_seconds':offset,
                'filtered_front_sample':raw.get('filtered_onset_sample'),'raw_causal_peak_sample':raw.get('raw_peak_sample'),
                'low_body_sample':round(row['low_body']/ANALYSIS_RATE*sr) if row.get('low_eligible') else None,
                'low_eligible':bool(row.get('low_eligible')),'bright_support':bool(c and c['bright_support']),
                'source_primary_observed':two,'source_primary_within_3ms':bool(two and abs(offset)<=CLOCK_TOLERANCE_SECONDS),
                'holdout':bool(row.get('holdout',_held(t,nominal))),'status':'two_independent_views_causal_primary' if two else 'inferred_quarter_or_ambiguous_source_event'})
        supported=[r for r in observations if r['source_primary_observed']];ok=[r for r in supported if r['source_primary_within_3ms']]
        h=[r for r in observations if r['holdout']];h_ok=[r for r in h if r['source_primary_within_3ms']];h_supported=[r for r in h if r['source_primary_observed']]
        h_zones={_zone(times[r['beat_index']],nominal) for r in h_ok};all_zones={_zone(times[r['beat_index']],nominal) for r in ok}
        if (len(ok)<max(16,.12*len(samples)) or len(h_ok)<max(8,.08*len(h)) or len(h_zones)<2 or len(all_zones)<3 or
            len(ok)<.70*len(supported) or len(h_ok)<.70*len(h_supported)):
            raise UnconfirmedGrid('Distributed withheld causal front support is insufficient for a global constant lattice')
        # A known primary contradiction remains in observations for later local
        # source checks; it is not silently discarded to improve coverage.
        mapped=Counter();off=0
        for t in original_beats:
            i=_nearest(times,t)
            if abs(times[i]-t)<=.125*rp:mapped[i]+=1
            else:off+=1
        if len(mapped)<.65*len(samples) or sum(mapped.values())<.75*len(original_beats):raise UnconfirmedGrid('Quarter association ambiguous or octave disagreement with source model')
        meter=_meter_evidence(mono,times,rp,original_down,beats_per_bar=beats_per_bar)
        downbeat_indices=list(range(meter[f'phase_mod{beats_per_bar}'],len(samples),beats_per_bar))
        result={**base,'status':CONFIRMED,'corrected_beat_samples':samples,'corrected_beats_seconds':times,'downbeat_indices':downbeat_indices,
            'corrected_bpm':60/rp,'source_clock_period_seconds':rp,'causal_clock_intercept_seconds':ra,'observations':observations,
            'meter_evidence':meter,'clock_evidence':{'low_coherence':coherence,'low_period_seconds':lp,'upper_period_seconds':up,
                'raw_period_seconds':rp,'low_fit_inliers':int(sum(lin)),'upper_fit_inliers':uin,'upper_family_count':upper_count,
                'raw_fit_inliers':int(sum(rin)),'raw_training_observations':len(raw_train),'raw_cluster_count':best[0],
                'raw_minus_upper_offsets_seconds':_summary(offsets),'low_peak_minus_upper_phase_seconds':la-ua,'maximum_independent_accumulated_drift_seconds':max(drifts)},
            'coverage':{'quarters':len(samples),'supported_source_primaries':len(supported),'supported_within_3ms':len(ok),
                'supported_outside_3ms':len(supported)-len(ok),'heldout_quarters':len(h),'heldout_supported':len(h_supported),
                'heldout_supported_within_3ms':len(h_ok),'heldout_supported_zones':sorted(h_zones),'all_supported_zones':sorted(all_zones),
                'supported_offset_seconds':_summary([r['raw_front_offset_seconds'] for r in supported]),
                'heldout_offset_seconds':_summary([r['raw_front_offset_seconds'] for r in h_supported])},
            'model_mapping':{'near_quarter_events':sum(mapped.values()),'unique_mapped_quarters':len(mapped),
                'duplicate_near_quarter_events':sum(v-1 for v in mapped.values()),'off_quarter_events':off},
            'source_timing_tolerance_seconds':CLOCK_TOLERANCE_SECONDS,'all_inferred_quarters_are_not_observations':True,
            'reference_convention':{'rate':REFERENCE_RATE,'band_hz':list(REFERENCE_BAND),'pre_samples':REFERENCE_PRE,
                'full_post_samples':REFERENCE_FULL_POST,'initial_post_samples':REFERENCE_INITIAL_POST,'min_correlation':REFERENCE_MIN_CORRELATION,
                'min_margin':REFERENCE_MIN_MARGIN,'initial_min_margin':REFERENCE_INITIAL_MIN_MARGIN}}
        # Evidence identity covers actual per-beat observation statuses, not
        # merely the corrected uniform lattice.
        result['binding_sha256']=evidence_binding(result)
        return _plain(result)
    except UnconfirmedGrid as exc:return {**base,'reason':str(exc)}


def evidence_binding(evidence):
    fields=('schema','status','auto_applied','source_sha256','decoder_identity','source_sample_rate','source_frames',
            'corrected_beat_samples','corrected_beats_seconds','downbeat_indices','corrected_bpm','source_clock_period_seconds',
            'causal_clock_intercept_seconds','observations','meter_evidence','clock_evidence','coverage','model_mapping','reference_convention',
            'original_model_grid','neural_event_mapping')
    body={k:evidence.get(k) for k in fields}
    # Reviewed-grid protection is a separate optional binding; existing
    # automatic model review receipts retain their exact prior identity.
    for k in ('reviewed_grid_preserved','reviewed_anchor_times_seconds','reviewed_downbeat_times_seconds','original_reviewed_grid','beats_per_bar'):
        if k in evidence:body[k]=evidence[k]
    return _digest(body)


def native_rate(source,ffmpeg):
    """Read stream rate only; actual source decoding always uses configured FFmpeg."""
    import soundfile as sf
    try:
        rate=int(sf.info(source).samplerate)
        if rate>0:return rate
    except (OSError,ValueError,RuntimeError):pass
    # Fallback for codec/container types unsupported by libsndfile metadata.
    probe=subprocess.run([ffmpeg,'-nostdin','-hide_banner','-v','info','-i',str(source),'-map','0:a:0','-vn','-t','0','-f','null','-'],capture_output=True,timeout=20)
    text=probe.stderr.decode('utf-8',errors='replace')
    for line in text.splitlines():
        if 'Stream #' in line and ' Audio:' in line:
            m=re.search(r'\b(\d{4,6})\s*Hz\b',line)
            if m:return int(m.group(1))
    raise UnconfirmedGrid('Native input stream sample rate unavailable')


def decode_native_source(source,ffmpeg,*,sample_rate,expected_duration=None,expected_frames=None):
    from .resources import memory_policy
    sr=int(sample_rate);estimate=int((expected_frames or math.ceil(float(expected_duration or 600)*sr))*8*4+128*1024**2)
    if estimate>memory_policy()['buffer_budget_bytes']:raise UnconfirmedGrid('Native source review exceeds current buffer admission')
    cmd=[str(ffmpeg),'-nostdin','-hide_banner','-v','error','-xerror','-threads','1','-i',str(source),'-map','0:a:0','-vn','-ac','2','-ar',str(sr),'-threads','1','-c:a','pcm_f32le','-f','f32le','pipe:1']
    result=subprocess.run(cmd,capture_output=True,timeout=180)
    if result.returncode or not result.stdout or len(result.stdout)%8:raise UnconfirmedGrid('Native FFmpeg source PCM unavailable')
    x=np.frombuffer(result.stdout,dtype='<f4').reshape(-1,2)
    if expected_frames is not None and len(x)!=expected_frames:raise UnconfirmedGrid('Native decoded source frame identity changed')
    if expected_duration is not None and abs(len(x)/sr-expected_duration)>max(.004,2/sr):raise UnconfirmedGrid('Native source and model decode time origins/durations differ')
    return x


def review_source_path(source,ffmpeg,beats,downbeats,bpm,*,source_sha256,model_meter_accepted,model_duration,beats_per_bar=4):
    if not model_meter_accepted or bpm is None or len(beats)<64 or len(downbeats)<12:
        return {'schema':SCHEMA,'status':'unconfirmed','auto_applied':False,'source_sha256':source_sha256,'reason':'unsupported model meter or insufficient original events'}
    try:
        from .execution import current,sha256,identity
        source=Path(source).resolve(strict=True);before=source.stat()
        exact=current().digest(source) if current() else sha256(source)
        if exact!=source_sha256:raise ValueError('Original source changed before native onset review')
        rate=native_rate(source,ffmpeg);audio=decode_native_source(source,ffmpeg,sample_rate=rate,expected_duration=model_duration)
        after=source.stat();observed=current().digest(source) if current() else sha256(source)
        if observed!=source_sha256 or (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
            raise ValueError('Original source changed during native onset review')
        result=review_source(audio,rate,beats,downbeats,bpm,source_sha256=source_sha256,model_meter_accepted=True,beats_per_bar=beats_per_bar)
        if result.get('status')==CONFIRMED:
            result['decoder_identity']=identity(ffmpeg);result['binding_sha256']=evidence_binding(result)
        return result
    except (UnconfirmedGrid,OSError,subprocess.TimeoutExpired) as exc:
        return {'schema':SCHEMA,'status':'unconfirmed','auto_applied':False,'source_sha256':source_sha256,'reason':str(exc)}


def matched_neural_evidence(old_times,corrected_times,probabilities,period):
    """Only actual old model events may supply their original probabilities."""
    old=[float(t) for t in old_times];new=[float(t) for t in corrected_times];mapped=defaultdict(list)
    for j,t in enumerate(old):
        i=_nearest(new,t)
        if abs(t-new[i])<=.125*period:mapped[i].append(j)
    rows=[];names=('neural_downbeat_probability_by_beat','neural_beat_probability_by_beat')
    if any(len(probabilities.get(k,[]))!=len(old) for k in names):return [],{}
    for i,t in enumerate(new):
        options=mapped.get(i,[]);j=min(options,key=lambda k:(abs(old[k]-t),k)) if options else None
        rows.append({'corrected_index':i,'old_event_index':j,'other_nearby_old_events':[k for k in options if k!=j],
            **{k:probabilities[k][j] if j is not None else None for k in names}})
    complete=all(row['old_event_index'] is not None for row in rows)
    return rows,({k:[row[k] for row in rows] for k in names} if complete else {})


def apply_model_review(review,beats,downbeats,grid_info,diagnostics):
    """Apply a confirmed changed source lattice without inflating model trust.

    Unsupported/ambiguous/imported records retain their original path.
    A fresh near-equivalent measurement binds the exact sample lattice too,
    preventing repeat body-phase recalibration. This optional correction may
    not destroy an existing local-neural route by inventing probabilities.
    """
    review=deepcopy(review);old_b=[float(t) for t in beats];old_d=[float(t) for t in downbeats]
    if review.get('status')!=CONFIRMED or grid_info.get('status')!='model_predicted' or grid_info.get('human_reviewed'):
        return old_b,old_d,grid_info,diagnostics,review
    model=grid_info.get('metrical_decode') or {}
    if model.get('accepted') and model.get('meter')!=review.get('beats_per_bar',4):
        review.update(auto_applied=False,reason='Source clock and accepted model meter disagree')
        return old_b,old_d,grid_info,diagnostics,review
    new=review['corrected_beats_seconds'];new_d=[new[i] for i in review['downbeat_indices']]
    names=('neural_downbeat_probability_by_beat','neural_beat_probability_by_beat')
    old_probs={k:deepcopy(grid_info.get(k,[])) for k in names}
    neural_mapping,mapped=matched_neural_evidence(old_b,new,old_probs,review['source_clock_period_seconds'])
    review['original_model_grid']={'beats_seconds':old_b,'downbeats_seconds':old_d,'original_grid_info':deepcopy(grid_info),
        'original_diagnostics':deepcopy(diagnostics)};review['neural_event_mapping']=neural_mapping
    same=(len(old_b)==len(new) and len(old_d)==len(new_d) and all(abs(a-b)<=CLOCK_TOLERANCE_SECONDS for a,b in zip(old_b,new)) and
        all(abs(a-b)<=CLOCK_TOLERANCE_SECONDS for a,b in zip(old_d,new_d)))
    if float(diagnostics.get('confidence') or 0.)<.75 and not mapped:
        review['reason']='Retain prior local-neural validation route; incomplete old neural events are not invented on a corrected array';review['binding_sha256']=evidence_binding(review)
        return old_b,old_d,grid_info,diagnostics,review
    new_grid=deepcopy(grid_info)
    for k in names:new_grid.pop(k,None)
    new_grid.update(mapped);new_grid['first_downbeat_s']=new_d[0]
    new_grid['native_onset_grid_scope']='independent source clock geometry; original model confidence and original incomplete neural evidence preserved separately'
    adjusted=deepcopy(diagnostics)
    # These are deterministic lattice facts, not a model-posterior upgrade.
    # Existing model confidence/regularity/onset reliability remain unchanged.
    adjusted.update(bpm=review['corrected_bpm'],meter=review.get('beats_per_bar',4),meter_consistency=1.,downbeat_alignment_max_seconds=0.,downbeat_alignment_median_seconds=0.)
    review['auto_applied']=True
    review['reason']='Existing near-equivalent geometry confirmed and sample-bound; protect causal phase against repeat body calibration' if same else 'Independent causal source clock confirms changed quarter geometry'
    review['binding_sha256']=evidence_binding(review)
    return new,new_d,new_grid,adjusted,review


def bind_reviewed_source_clock(review,beats,downbeats,grid_info):
    """Protect independently confirmed user anchors, never replace them.

    This does not upgrade an explicit reviewed grid to a different phase or
    invent missing user beats. Unequal ordinals or any >3ms disagreement leave
    the previous reviewed/manual route unchanged.
    """
    out=deepcopy(review);old_b=[float(t) for t in beats];old_d=[float(t) for t in downbeats]
    if out.get('status')!=CONFIRMED or not grid_info.get('human_reviewed') or grid_info.get('status')!='reviewed':return out
    new=out['corrected_beats_seconds'];new_d=[new[i] for i in out['downbeat_indices']]
    if (len(old_b)!=len(new) or len(old_d)!=len(new_d) or any(abs(a-b)>CLOCK_TOLERANCE_SECONDS for a,b in zip(old_b,new)) or
        any(abs(a-b)>CLOCK_TOLERANCE_SECONDS for a,b in zip(old_d,new_d))):
        out['reason']='Independent source clock does not establish exact reviewed quarter/bar ordinals within unchanged tolerance; preserve legacy reviewed route';return out
    out.update(auto_applied=True,reviewed_grid_preserved=True,reviewed_anchor_times_seconds=old_b,
        reviewed_downbeat_times_seconds=old_d,original_reviewed_grid=deepcopy(grid_info),
        reason='Independent source clock confirms same reviewed quarter/bar ordinals; reviewed anchors preserved exactly')
    out['binding_sha256']=evidence_binding(out);return out


def remap_structural_cues(cues,evidence):
    """Reindex existing physical CUE proposals without moving off-grid material."""
    if not evidence.get('auto_applied'):return deepcopy(cues),[]
    beats=evidence['corrected_beats_seconds'];period=evidence['source_clock_period_seconds'];bars={i:n for n,i in enumerate(evidence['downbeat_indices'])}
    result=[];unresolved=[]
    for cue in cues:
        original=float(cue.get('time',cue.get('seconds')));i=_nearest(beats,original)
        if abs(beats[i]-original)>.125*period:
            unresolved.append({'original_cue':deepcopy(cue),'nearest_corrected_beat_index':i,'offset_seconds':beats[i]-original,
                'reason':'old structural cue off corrected quarter; not silently moved'});continue
        c=deepcopy(cue);c['time']=c['seconds']=beats[i];c['beat_index']=i
        if i in bars:c['bar_index']=bars[i];c['bars_available_after']=len(bars)-bars[i]-1;c['grid_anchor']='downbeat'
        else:
            c.pop('bar_index',None);c.pop('downbeat_model_probability',None);c['bars_available_after']=(len(beats)-i-1)//4;c['grid_anchor']='beat'
        c['native_onset_grid_remap']={'original_time':original,'original_beat_index':cue.get('beat_index'),'original_bar_index':cue.get('bar_index'),
             'original_grid_anchor':cue.get('grid_anchor'),'original_downbeat_model_probability':cue.get('downbeat_model_probability'),
             'corrected_source_sample':evidence['corrected_beat_samples'][i],'same_physical_position':True,'new_structural_confidence_measured':False}
        result.append(c)
    return result,unresolved


def confirmed_record(record):
    """Fail closed on stale evidence (loops/edited timelines/imports)."""
    e=record.get('native_onset_grid') or {};p=record.get('provenance') or {};grid=record.get('grid') or {}
    reviewed=bool(grid.get('human_reviewed'))
    if (e.get('schema')!=SCHEMA or e.get('status')!=CONFIRMED or not e.get('auto_applied') or
        record.get('grid_status')!=('reviewed' if reviewed else 'model_predicted') or e.get('source_sha256')!=p.get('source_sha256') or
        reviewed!=bool(e.get('reviewed_grid_preserved'))):return None
    try:
        if e.get('binding_sha256')!=evidence_binding(e):return None
        sr=int(e['source_sample_rate']);samples=e['corrected_beat_samples'];beats=record['beats'];indices=e['downbeat_indices']
        exact_times=e['corrected_beats_seconds']
        m=e.get('beats_per_bar',4)
        if type(m) is not int or m not in (3,4) or (grid.get('meter_declared') or grid.get('meter') or m)!=m:return None
        if (len(samples)!=len(beats) or len(exact_times)!=len(samples) or any(abs(float(t)*sr-s)>.0001 for t,s in zip(exact_times,samples)) or
            any(type(s)is not int for s in samples) or
            any(b<=a for a,b in zip(samples,samples[1:])) or not indices or not 0<=indices[0]<m or indices!=list(range(indices[0],len(samples),m))):return None
        bars=record['downbeats']
        if len(bars)!=len(indices):return None
        if reviewed:
            supplied=e['reviewed_anchor_times_seconds'];supplied_bars=e['reviewed_downbeat_times_seconds']
            if list(beats)!=supplied or list(bars)!=supplied_bars or any(abs(a-b)>CLOCK_TOLERANCE_SECONDS for a,b in zip(supplied,exact_times)):
                return None
            if any(abs(a-exact_times[i])>CLOCK_TOLERANCE_SECONDS for i,a in zip(indices,supplied_bars)):return None
        elif any(abs(float(t)*sr-s)>.51 for t,s in zip(beats,samples)) or any(abs(float(t)*sr-samples[i])>.51 for i,t in zip(indices,bars)):
            return None
        return e
    except (KeyError,ValueError,TypeError,OverflowError):return None


def window_binding(evidence,times,sample_rate):
    grid=evidence.get('reviewed_anchor_times_seconds') or [s/evidence['source_sample_rate'] for s in evidence['corrected_beat_samples']];times=list(times)
    if not times:return None
    first=_nearest(grid,float(times[0]));last=first+len(times)-1
    if last>=len(grid) or any(abs(float(t)-grid[first+i])>1/sample_rate+1e-6 for i,t in enumerate(times)):return None
    return first,last


def source_control_evidence(record,existing,*,ffmpeg=None):
    """Pass exact source binding to native controls without losing old route."""
    e=confirmed_record(record)
    if not e or record.get('kick_evidence'):return existing  # explicit reviewed/user control wins
    out=deepcopy(existing or {})
    for role in ('head','tail'):
        out.setdefault(role,{})['confirmed_native_onset_grid']={'evidence':e,'source_path':str(record['path']),
            'source_sha256':e['source_sha256'],'binding_sha256':e['binding_sha256'],
            **({'decoder_executable':str(ffmpeg)} if ffmpeg is not None else {})}
    return out
