"""Recover a local *search clock* when attacks walk out of their cells.

This is a proposal for a new measurement, not a list of detections. Samples
on that clock may be silent. A proposed clock cannot move a production cue,
a bar boundary or an already rendered deck.
"""
from numbers import Integral

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d
from scipy.signal import butter, sosfilt

from .pulse_clock import subdivision_guides


def _flux(pcm, rate, hop):
    """Joint-channel novelty at about 2 ms, never used as a sample position."""
    length = len(pcm)//hop
    out = np.zeros(length)
    for low, high, weight, span in ((34,205,1.2,6), (205,2100,.8,4),
                                     (2100,min(rate*.44,13000),.7,3)):
        sos = butter(2, (low,high), btype='bandpass', fs=rate, output='sos')
        y = sosfilt(sos,pcm[:length*hop],axis=0)
        level = np.sqrt(np.mean(y.reshape(length,-1)**2,axis=1))
        power = uniform_filter1d(level, span, mode="nearest")
        contrast = np.maximum(power[span:]-power[:-span],0.)
        local = maximum_filter1d(power, size=round(2*rate/hop), mode='nearest')
        salience = contrast / np.maximum(local[span:],.0005)
        # Each band votes once. Do not let a single loud breakdown control
        # the timing of unrelated bars of a changing arrangement.
        out[span//2:span//2+len(salience)] += weight*np.sqrt(salience)
    return gaussian_filter1d(out, 2.2, mode="constant")


def _scores(curve, centres, hop):
    idx = np.rint(centres/hop).astype(np.int64)
    return curve[np.clip(idx,0,len(curve)-1)]


def _clock(curve, clock, n, rate, hop, train, role):
    """Search only a bounded neighbourhood of the proposed beat duration."""
    period = float(clock[-1]-clock[0])/n
    origin = 0 if role=='head' else n
    offsets = np.arange(n)-origin
    delta = min(.12,2./n)
    p = period*np.linspace(1-delta,1+delta,2*int(np.ceil(delta*n*period/(2*hop)))+1)
    shifts = np.arange(-round(.21*period/hop),round(.21*period/hop)+1)*hop
    marks = clock[origin]+shifts
    # Keep the complete selected interval and the end boundary in the PCM.
    # Never extrapolate a crop to recover a different amount of music.
    valid = ((marks[None,:]-origin*p[:,None] >= 0) &
             (marks[None,:]+(n-origin-.25)*p[:,None] < (len(curve)-1)*hop))
    weight = np.zeros(valid.shape)
    # Small blocks avoid allocating observations for every candidate clock.
    for i in np.flatnonzero(train):
        weight += _scores(curve,marks[None,:]+offsets[i]*p[:,None],hop)
    weight[~valid] = -np.inf
    if not np.any(valid):
        return
    best = np.unravel_index(np.argmax(weight),weight.shape)
    # Refine coarse phase and period using the same training beats.
    base = marks[best[1]]
    step = p[best[0]]
    starts = base+np.arange(-2,2.1,.25)*hop
    periods = step+np.arange(-2,2.1,.25)*hop/n
    trial = starts[None,:,None]+periods[:,None,None]*(np.arange(n+1)-origin)
    score = _scores(curve,trial[:,:,:-1][:,:,train],hop).mean(axis=2)
    score[(trial[:,:,0]<0)|(trial[:,:,-1]-.25*periods[:,None]>=(len(curve)-1)*hop)] = -np.inf
    return np.rint(trial[np.unravel_index(np.argmax(score),score.shape)]).astype(np.int64)


def propose_clock(source, drums, quarters, rate, *, role, beats_per_bar=4):
    """Return a held-out proposal, never a drum count or an authorization.

    Supply the original quarter positions, including the right boundary,
    in the exact local sample clock of the two waveforms. No zero padding.
    """
    q = np.asarray(quarters)
    if (role not in ('head','tail') or not isinstance(beats_per_bar,Integral) or
            beats_per_bar not in (3,4) or not isinstance(rate,Integral) or
            not 16000<=rate<=192000 or q.dtype.kind not in 'iu' or q.ndim!=1 or len(q)<2
            or source.ndim!=2 or source.shape[1]!=2 or drums.shape!=source.shape
            or any(x.dtype.kind!='f' or not np.isfinite(x).all() for x in (source,drums))):
        raise ValueError("Invalid local clock or audio")
    n = len(q)-1
    if n < 4*beats_per_bar or n > 256:
        return
    cells = subdivision_guides(q)
    if min(np.diff(cells)) < .06*rate or cells[-1]>=len(source):
        return
    hop = round(rate*.002)
    mix = _flux(source,rate,hop)
    layer = _flux(drums,rate,hop)
    if min(mix.max(),layer.max()) < .1:
        return
    candidate = _regular_clock(mix, layer, q, rate, hop, role, beats_per_bar)
    if candidate is not None:
        return candidate
    from .pulse_flexible import _flexible_clock
    fallback = _flexible_clock(mix, layer, q, rate, hop, role, beats_per_bar)
    if fallback is not None:
        positions = subdivision_guides(fallback['quarters'])
        if min(np.diff(positions)) >= .06*rate and positions[-1] < len(source):
            return fallback


def _regular_clock(mix, layer, q, rate, hop, role, beats_per_bar):
    n = len(q)-1
    # Do not let source-only guitar or leaked vocals vote on their own.
    joint = np.sqrt(mix*layer)
    bars = np.arange(n)//beats_per_bar
    folds = []
    for part in (0,1):
        test = bars%2==part
        ticks = _clock(joint,q,n,rate,hop,~test,role)
        if ticks is None or min(np.diff(ticks)) < .24*rate:
            return
        scores = []
        for view in (mix,layer):
            prior = _scores(view,q[:-1][test],hop)
            proposed = _scores(view,ticks[:-1][test],hop)
            vs = np.mean(proposed)
            if vs < max(.08,1.15*float(np.mean(prior))):
                return
            scores.append(dict(old=float(np.mean(prior)),new=float(vs)))
        folds.append((ticks,scores))
    # Both independent bar sets should identify one physical pulse train.
    separation = int(np.max(abs(folds[0][0]-folds[1][0])))
    if separation > .018*rate:
        return
    ticks = _clock(joint,q,n,rate,hop,np.ones(n,dtype=bool),role)
    if (ticks is None or np.min(np.diff(subdivision_guides(ticks))) < .06*rate or
            np.max(abs(ticks-q)) < .015*rate or
            any(np.max(abs(ticks-t))>.018*rate for t,s in folds)):
        return
    return dict(quarters=ticks.tolist(),role=role,beats_per_bar=int(beats_per_bar),
                bpm=float(60*rate*n/(ticks[-1]-ticks[0])),
                fold_separation_samples=separation,validation=[s for t,s in folds],
                shift_samples=(ticks-q).tolist(), scope="search_only")

def compare_search(source, drums, quarters, rate, previous, *, role, beats_per_bar=4,
                   origin_frame=0):
    """Propose and remeasure. Never silently combine different indexings.

    Reports keep both maps separate. The improvement is meaningful only
    when coverage also survives the beginning, middle and end comparisons.
    In particular, more hats on the second half cannot compensate for
    missing bass hits at the entrance.
    """
    from .review_events import analyze_percussion
    cells = subdivision_guides(quarters, origin_frame=origin_frame)
    if len(previous)!=len(cells) or any(
            r["guide"]!=int(g) or r["slot"]!=i
            for i,(r,g) in enumerate(zip(previous,cells))):
        raise ValueError("Original evidence does not use the supplied source clock")
    fit = propose_clock(source,drums,quarters,rate,role=role,beats_per_bar=beats_per_bar)
    if fit is None:
        return
    ticks = subdivision_guides(fit["quarters"], origin_frame=origin_frame)
    current = analyze_percussion(source,drums,ticks,rate,beats_per_bar=beats_per_bar)
    segments = []
    n = len(quarters)-1
    def count(seq, start, end):
        return [sum(bool(r.get("event")) and not r.get("clipped")
                    for r in seq[4*start+phase:4*end:4]) for phase in range(4)]
    for i in range(3):
        start, stop = i*n//3, (i+1)*n//3
        segments.append(dict(start=start,stop=stop,old=count(previous,start,stop),
                             measured=count(current,start,stop)))
    old, new = count(previous,0,n), count(current,0,n)
    # An advisory, never a pass on a recording or a production edit.
    fit.update(rows=current, previous=old, measured=new, sections=segments,
               better_quarter_coverage=bool(new[0]>old[0] and all(
                   s["measured"][0]>=s["old"][0] for s in segments)))
    return fit
