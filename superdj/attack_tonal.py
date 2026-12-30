"""Measure the leading edge of a new, narrow-band sound in original stereo.

This is a listening aid. A pitched percussion sound, a synthesizer and a
voice can all pass. Fit the body first and infer the rise on the sample
clock. No template frequencies, labels, or inferred beat times enter the
fit. Stereo projections, several prediction filters and two time spans
are necessary because differentiation alone can pick the wrong cycle.
"""
from __future__ import annotations

import numpy as np
from scipy import fft


def _peaks(source, centre, radius, rate):
    """Unbiased search across one subdivision, including early and late notes."""
    step = max(1, round(.002*rate))
    width = round(.014*rate)
    shots = np.arange(centre-radius, centre+radius+1, step)
    if shots[0] < width or shots[-1]+width > len(source):
        return []
    bins = fft.next_fast_len(width)
    win = np.hanning(width).astype("float32")
    full = source[shots[:,None] + np.arange(-width, width)[None,:]].reshape(-1, width, 2)
    spectra = fft.rfft(full*win[None,:,None], bins, axis=1)
    power = (np.abs(spectra)**2).sum(axis=2)
    prev, new = power[::2], power[1::2]
    band = np.arange(new.shape[1])*rate/bins
    valid = (band >= 265) & (band < .43*rate)
    # Tilt for low-frequency masking. Keep narrow, new energy
    # supported by both the envelope and a locally coherent partial.
    total = new.sum(1,keepdims=True)
    freq = np.clip(band/1200, .1, 4)
    d = new*freq
    conc = np.maximum(new/(1e-8+total), d/(1e-8+d.sum(1,keepdims=True)))
    z = np.pad(prev, ((0,0),(1,1)))
    old = z[:,1:-1] + .5*(z[:,2:] + z[:,:-2])
    gain = new/(old + 1.e-6 + .0003*total)
    score = np.where(valid & (gain>6) & (conc>.09), np.sqrt(conc)*np.log1p(gain), 0.)
    found = []
    for _ in range(3):
        a,b = np.unravel_index(np.argmax(score),score.shape)
        if score[a,b] <= 0.:
            break
        peak = int(shots[a])
        v = float(score[a,b])
        # log-parabolic frequency interpolation
        lo, mid, hi = np.log(1.e-12+new[a,b-1:b+2])
        bend = float((hi-lo)/max(1.e-6, 2*mid-lo-hi))
        f = float((b+.5*np.clip(bend,-1,1))*rate/bins)
        found.append(dict(start=peak, centre=f, contrast=float(gain[a,b]),
                          share=float(conc[a,b]), score=v))
        score[np.abs(shots-peak)<.009*rate,:]=0.
        score[:,np.abs(band-f)<135.]=0.
    return found


def _ramp(y, p, a, lo, hi, rate):
    """Fit a continuous rising envelope with unknown start and attack length."""
    dat = y[1:]-a*y[:-1]
    u = p[1:]
    d = u-a*p[:-1]
    t = np.arange(len(d))
    b = t*d+u
    # Compare against a model with no new tone. For a ramp of L samples
    # starting at q, the differentiated wave on [q,q+L) is (b-q*d)/L.
    # After the attack the entire wave is present. Use prefix sums to
    # search all origins without quantising to an STFT hop.
    terms = np.stack((d*d, 2*d*b, b*b, dat*d, dat*b, dat*dat))
    S = np.pad(np.cumsum(terms,axis=1), ((0,0),(1,0)))
    def score(q, length):
        stop = q+length
        u2, ub, b2, du, db, _ = S[:,stop]-S[:,q]
        roll = (b2-q*ub+q*q*u2)/length**2-2*(db-q*du)/length
        flat = (S[0,-1]-S[0,stop])-2*(S[3,-1]-S[3,stop])
        return roll+flat
    step = max(1, round(.000125*rate))
    limit = round(.004*rate)
    count = np.unique(np.r_[1, 2, np.arange(step, limit+1, step)])
    q = np.arange(max(0,lo-1), min(len(dat)-limit, hi))
    if not len(q):
        return
    cost = score(q[None,:], count[:,None])
    i, j0 = np.unravel_index(cost.argmin(), cost.shape)
    durations = np.arange(max(1, count[i]-step),min(count[i]+step,limit+1))
    q1 = q[max(0,j0-step):j0+step+1]
    fine = score(q1[None,:], durations[:,None])
    i1,j1 = np.unravel_index(fine.argmin(), fine.shape)
    start = int(q1[j1])
    rise = int(durations[i1])
    best = float(fine[i1, j1])
    far = np.abs(q-start)*4000>rate
    if not far.any() or not (lo < start < hi-2) or best>=0:
        return
    delta = (cost[:,far].min()-best)/(max(1.e-12,S[5,start])/max(1,start))
    return dict(pos=start+1, length=rise, sharp=float(delta),
                fit=float(-best/max(1.e-12,S[5,-1]-S[5,start])))

def _carrier(tape, rate, f, a, lower, upper):
    """Estimate free frequency and decay on the body following an attack."""
    y = tape[1:]-a*tape[:-1]
    obs = y[lower-1:upper]
    u = np.arange(len(obs)+1)*1.e3/rate
    beta = 2*np.pi*f/1000
    d = .05
    # Fit the two quadratures, then update frequency and decay in the
    # orthogonal residual space without assigning phase or start time.
    for _ in range(6):
        w = np.exp(-d*u)
        p = w[:,None]*np.column_stack((np.cos(beta*u),np.sin(beta*u)))
        b = p[1:]-a*p[:-1]
        A, *_ = np.linalg.lstsq(b, obs, rcond=1.e-7)
        err = obs-b@A
        v = (p*u[:, None])
        v = v[1:]-a*v[:-1]
        v -= b@np.linalg.lstsq(b,v,rcond=1.e-7)[0]
        jac = np.column_stack(((v@A).ravel(),(v@np.vstack((A[1],-A[0]))).ravel()))
        inc = np.linalg.lstsq(jac,err.ravel(),rcond=1.e-7)[0]
        beta += float(np.clip(inc[1],-.07,.07))
        d = float(np.clip(d-inc[0],-.08,.27))
        if abs(beta*1000/(2*np.pi)-f)>65:
            return
        if abs(inc[0])+abs(inc[1])<.00005:
            break
    u0 = (np.arange(len(tape))-(lower-1))*1000./rate
    p0 = np.exp(-d*u0)[:,None]*np.column_stack((np.cos(beta*u0),np.sin(beta*u0)))
    spectra, axes = np.linalg.eigh(A.T@A)
    if spectra[-1] < 1.e-11:
        return
    axis = axes[:,-1]
    power = float(np.mean((b@A@axis)**2))
    shape = 1.-float(spectra[0]/spectra[-1])
    quality = 1. - np.sum((err@axis)**2)/max(1.e-16, np.sum((obs@axis)**2))
    return dict(signal=tape@axis, reference=p0@(A@axis), frequency=float(beta*1000/(2*np.pi)),
                strength=power, coherence=shape, quality=float(quality), decay=d)


def _tone_trial(x, seed, f, rate, a, *, second=False):
    pre = round(.020*rate)
    post = round(.025*rate)
    if seed < pre or seed+post>len(x):
        return
    raw = x[seed-pre:seed+post].astype(float)
    hist = raw[:pre-round(.005*rate)]
    prev = hist[1:]-a*hist[:-1]
    cov = prev.T@prev/len(prev)
    w, V = np.linalg.eigh(cov)
    tape = raw@(V/np.sqrt(np.maximum(w,max(w[-1]*.001,1.e-10))))
    start = pre+round(.006*rate)
    limit = pre+round(.019*rate)
    for _ in range(3):
        model = _carrier(tape,rate,f,a,start,limit)
        if not model or model["quality"]<.15:
            return
        ans = _ramp(model.pop("signal"), model.pop("reference"), a,
                    pre-round(.004*rate), pre+round(.008*rate), rate)
        if not ans:
            return
        start = ans["pos"] + ans["length"] + round(.00040*rate)
        limit = min(len(tape)-1,start+round((.009 if second else .015)*rate))
        f = model["frequency"]
    return dict(frame=seed+ans["pos"]-pre, **ans, **model)


def _measure(x, centre, radius, rate, prior):
    peaks = _peaks(x, centre, radius, rate)
    if not peaks:
        return
    top = peaks[0]
    f, seed = top["centre"], top["start"]
    if (f < 310 or top["score"] < 3 or top["share"] < .30
            or (len(peaks) > 1 and top["score"] < 1.6*peaks[1]["score"])):
        return
    # In the middle register the background rings for much longer than
    # 250 us. Only a sharp discontinuity can support a new start there.
    views = []
    for alpha, short in ((.93, False), (.65, False), (.86, True), (.25, True)):
        v = _tone_trial(x, seed, f, rate, alpha, second=short)
        if (v and v["quality"] >= .63 and v["fit"] > .52
                and v["coherence"] > .94 and .008 < v["decay"] < .2
                and v["sharp"] > 5):
            if (v["sharp"] < 10 or (f < 2000 and v["length"]*10000 > rate)
                    or abs(v["frequency"]-f) > 55):
                return
            views.append(dict(v, emphasis=alpha, short=short))
    if {v["short"] for v in views} != {False, True}:
        return
    trials = sorted(v["frame"] for v in views)
    if ((trials[-1]-trials[0])*8000 > rate or
            any(abs(t-centre) > radius or
                (prior is not None and abs(t-prior)*4000 <= rate) for t in trials)):
        return
    t = trials[(len(trials)-1)//2]
    trials.remove(t)
    return dict(method="tonal_rise", frame=t, peak=top, views=views, trials=[t, *trials])


def tonal_rise(x, centre, radius, rate, prior=None):
    """Report a measured change only within the assigned source interval."""
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            return _measure(x, centre, radius, rate, prior)
    except (np.linalg.LinAlgError, FloatingPointError):
        return None
