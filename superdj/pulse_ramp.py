"""Locate a gradual percussive attack over a sustained tonal background.

Use only source and aligned percussion audio. A local causal predictor is
fitted separately to each recording before the suspected attack. It is
never fitted to the onset or rendered back into either signal.
"""
from copy import deepcopy

import numpy as np

from .review_percussion import _check_inputs


def _candidates(y, lo, hi, rate):
    # The maximum contrast is a rough analysis position, never a marker.
    def unit(seconds):
        return round(seconds*rate)
    step = max(1,unit(.00025))
    pos = np.arange(lo-unit(.003),hi+unit(.003)+1,step)
    end = unit(.008)
    left = unit(.010)
    tail = unit(.026)
    stop = unit(.038)
    offset = int(pos[0]-left)
    x = y[offset:int(pos[-1])+stop].astype(float)
    energy = np.r_[0.,np.cumsum((x*x).mean(axis=1))]
    i = pos-offset
    previous = (energy[i]-energy[i-left])/left
    burst = np.maximum(0.,(energy[i+end]-energy[i])/end)
    decay = (energy[i+stop]-energy[i+tail])/(stop-tail)
    ok = (burst>np.maximum(1.e-5,previous*12)) & (burst>3.2*decay)
    if not ok.any():
        return None
    score = np.where(ok,burst**1.6/(previous+burst*.002+1e-9),0.)
    peak = int(score.argmax())
    if np.any((score > .4*score[peak]) & (abs(pos-pos[peak]) > unit(.018))):
        return None
    return int(pos[peak])


def _residual(x, at, rate, span):
    # All regressors for the held-out interval precede the search. A
    # 13 ms gap prevents later samples from leaking into the prediction.
    left = at-round(span*rate)
    split = at-round(.006*rate)
    right = at+round(.010*rate)
    delay = round(.016*rate)
    taps = np.unique(np.rint(np.linspace(0,.006*rate,32)).astype(int))
    ticks = np.arange(left,right)
    z = x[ticks].astype(float)
    past = x[ticks[:,None]-delay-taps].astype(float)
    train = slice(0,split-left,max(1,rate//24000))
    for ch in (0,1):
        u = past[train,:,ch]
        A = u.T@u
        lam = max(1.e-8, np.trace(A)*.00001)
        A.flat[::len(taps)+1] += lam
        coef = np.linalg.solve(A,u.T@z[train,ch])
        z[:,ch] -= past[:,:,ch]@coef
    return z[split-left:]


def _arrival(z, rate):
    n = round(.002*rate)
    rms = np.sqrt(np.maximum(np.mean(z[:n]**2,axis=0),1.e-10))
    r = np.max(abs(z)/rms,axis=1)
    strong = np.flatnonzero(r[n:]>=5.5)+n
    if not len(strong):
        return None
    first = int(strong[0])
    if first < n+round(.0003*rate) or first>round(.010*rate):
        return None
    if np.mean(r[first:first+round(.004*rate)]>=6.) < .45:
        return None
    return first


def _evidence(x,y,at,rate,span):
    offsets = [_residual(a,at,rate,span) for a in (x,y)]
    left,right = [_arrival(z,rate) for z in offsets]
    if left is None or right is None or abs(left-right)>round(.00027*rate):
        return
    first = min(left,right)
    scores = []
    for duration in (.003,.006):
        sl = slice(first,first+round(duration*rate))
        a,b = [z[sl] for z in offsets]
        scores.append(float(np.sum(a*b)/max(1.e-16,np.linalg.norm(a)*np.linalg.norm(b))))
    if min(scores)<.94:
        return
    return [at+v-round(.006*rate) for v in (left,right)],min(scores),offsets


def _backtrack(data, first, rate, *, body=None):
    # Independent local prediction errors are normalized by their
    # pre-event energy, then projected onto their common stereo direction.
    ref = round(rate*.002)
    q = np.column_stack(data)
    q = q/np.sqrt(np.maximum(np.mean(q[:ref]**2,axis=0),1.e-10))
    u = q[first:first+round(.006*rate)]
    axis = np.linalg.eigh(u.T@u)[1][:,-1]
    sig = q@axis
    if abs(sig[first]) >= 15:
        return first
    left = max(ref,first-round(.00085*rate))
    right = first+round(.00024*rate)
    power = np.abs(np.fft.rfft(u@axis,n=rate//10))**2
    peak = np.argmax(power[2:])+2
    hertz = peak*10
    slow = False
    if (body is not None and hertz <= 250 and
            power[:45].sum() > .80*power.sum()):
        # A few ms of the first lobe do not resolve a bass fundamental.
        # Check it over the longer decay, then use enough of the leading
        # slope to distinguish a quiet ramp from extrapolation noise.
        residual = body - body.mean(axis=0)
        spectrum = np.abs(np.fft.rfft(residual, n=rate//10, axis=0))**2
        fundamental = 10*(np.argmax(spectrum.sum(axis=1)[2:])+2)
        if fundamental <= 250:
            hertz = fundamental
            left = max(ref, first-round(.00125*rate))
            right = min(len(sig), first+round(.00085*rate))
            slow = True
    if not slow and power[max(0,peak-20):peak+21].sum()<.66*power.sum():
        # No stable oscillation, keep the first clear innovation.
        return first
    # Fit the leading ramp constrained to be zero before the change.
    ticks = np.arange(left,right)
    t = ticks[:,None]-np.arange(left,first+1)[None,:]+1
    z = sig[ticks]
    f = 2*np.pi*hertz*t/rate
    a = np.maximum(t,0)*np.cos(f)
    b = np.maximum(t,0)*np.sin(f)
    aa,ab,bb = (a*a).sum(0),(a*b).sum(0),(b*b).sum(0)
    den = aa*bb-ab*ab
    if np.min(den)<1.e-12:
        return first
    ay,by = z@a,z@b
    p,r = (ay*bb-by*ab)/den,(by*aa-ay*ab)/den
    loss = ((z[:,None]-p*a-r*b)**2).sum(axis=0)
    width = max(2, round(.00020*rate))
    starts = np.arange(left, first+1)
    energy = np.r_[0., np.cumsum(sig*sig)]
    floor = max(1., float(np.mean(sig[:ref]**2)))
    strong = (energy[starts+width]-energy[starts]) >= 6*floor*width
    # Reject a predicted opposite-polarity precursor when its entire
    # first lobe is indistinguishable from the local noise. Do not reject
    # a slow monotone rise merely because the bass starts very softly.
    initial = p*np.cos(2*np.pi*hertz/rate)+r*np.sin(2*np.pi*hertz/rate)
    phase = (first+1-starts)*2*np.pi*hertz/rate
    detected = p*np.cos(phase)+r*np.sin(phase)
    supported = strong | (initial*detected >= 0)
    loss[~supported] = np.inf
    best = int(loss.argmin())
    if best==0 or loss[best]>5*len(ticks):
        if slow:
            return _backtrack(data, first, rate)
        return first
    return int(left+best)


def _ramp(x,y,lo,hi,rate):
    peak = _candidates(y,lo,hi,rate)
    if peak is None:
        return
    short = _evidence(x,y,peak,rate,.022)
    if short is None:
        return
    long = _evidence(x,y,peak,rate,.032)
    if long is None:
        long = _evidence(x,y,peak,rate,.017)
    if long is None:
        return
    times = short[0]+long[0]
    spread = max(times)-min(times)
    first = min(times)
    if spread>round(.00027*rate) or not lo+round(.001*rate)<=first<=hi-round(.001*rate):
        return
    # Only adjust a threshold crossing if the source and drum predictions
    # agree and the initial waveform is explained by one coherent ramp.
    start = int(peak)-round(.006*rate)
    shape = [_backtrack(item[2],first-start,rate)+start for item in (short,long)]
    if abs(shape[0]-shape[1]) <= max(1,round(rate*.0001)):
        first = max(shape)
    if not lo<=first<=hi:
        return
    return (int(first),int(spread),min(short[1],long[1]),times)


def recover_gradual(source, drums, events, rate, *, drum_start=0):
    """Supplement empty cells and refine approximate envelope timestamps.

    The signal threshold, model spread and first supported sample remain
    separate. This spread is not a bound on the true recording error.
    """
    if (not isinstance(drum_start,(int,np.integer)) or drum_start<0 or
            drum_start+len(drums)>len(source)):
        raise ValueError('Inconsistent percussion origin')
    guides = _check_inputs(source,[e['guide'] for e in events],rate,fast=True)
    _check_inputs(drums,guides-drum_start,rate,fast=True)
    result = deepcopy(events)
    if len(guides)<2:
        return result
    margin = round(rate*.060)
    for i,row in enumerate(result):
        if row['slot']!=i:
            raise ValueError('Unordered percussion cells')
        if (row.get('manual') or row.get('locked') or (row.get('event') or {}).get('tone_fit')):
            continue
        if row.get('clipped') or row['reason'] in (
                'digital_start','causal_edge','joint_break','verified_ramp'):
            continue
        prior = row.get('frame')
        pos = int(guides[i])
        left = int(guides[max(i,1)]-guides[max(0,i-1)])
        right = int(guides[min(i+1,len(guides)-1)]-guides[min(i,len(guides)-2)])
        lo = pos-min(round(.073*rate),(left-1)//2)
        hi = pos+min(round(.073*rate),(right-1)//2)
        if lo-margin<drum_start or hi+margin>drum_start+len(drums):
            continue
        # An existing sample after exact digital silence is stronger than
        # a model threshold. It may have a band label on a fast clock.
        if prior is not None:
            quiet = max(2,round(.001*rate))
            if all(t>=quiet and t<len(s) and not s[t-quiet:t].any() and s[t].any()
                   for s,t in ((source,prior),(drums,prior-drum_start))):
                continue
        # Shift only the origin used for the two views of the same sample.
        hit = _ramp(source[drum_start:], drums, lo-drum_start, hi-drum_start, rate)
        if hit is None:
            continue
        frame,spread,corr,times = hit
        frame += int(drum_start)
        if prior is not None and (not row.get('event') or
                abs(prior-frame)>round(.006*rate) or frame==prior):
            continue
        if any(result[k].get('frame') is not None and
               abs(frame-result[k]['frame'])<round(.026*rate)
               for k in (i-1,i+1) if 0<=k<len(result)):
            continue
        evidence = dict(method='verified_ramp',offset=frame-pos,
                        crossings=[int(v)+int(drum_start)-pos for v in times],
                        spread_samples=spread,stereo_correlation=corr)
        if prior is not None:
            evidence.update(prior_frame=int(prior),prior=row['event'])
        row.update(frame=frame,reason='verified_ramp',event=evidence)
    return result
