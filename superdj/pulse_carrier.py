"""Measure bass lags in the presence of a sustained pitched accompaniment.

Estimate the nuisance frequency from the music OUTSIDE the matched hit.
Remove the same subspace at every lag and from the reference. Neither the
grid nor the expected answer enters frequency selection or the fit.
"""
import numpy as np
from scipy.signal import fftconvolve, find_peaks


def adjacent_tone(source, axis, at, rate):
    """Dominant shared low partial or a sustained note following a break."""
    def spectrum(a, b):
        v = source[at+round(a*rate):at+round(b*rate)]@axis
        w = np.hanning(len(v))
        return 2*abs(np.fft.rfft(w*v, n=rate//2))[:100]/w.sum()

    if at < round(.210*rate) or at+round(.405*rate) > len(source):
        return None
    before, after = spectrum(-.210,-.008), spectrum(.202,.405)
    both = np.sqrt(before*after)
    candidates = []
    for i in find_peaks(both)[0]:
        f = _frequency(both, i, rate)
        if f > 100:
            f /= 2
        if not 29 <= f < 97 or both[i] < .005 or both[round(f*.5)] < .004:
            continue
        quality = both[round(f*.5)]+.75*both[round(f)]
        candidates.append((float(quality), f))
    if candidates:
        return max(candidates)[1]
    # The first stroke in a phrase can coincide with a new note. Require
    # support in both subsequent halves, outside every comparison window.
    i = int(after[14:62].argmax())+14
    if after[i] < .020 or not after[i-1] < after[i] > after[i+1]:
        return None
    a, b = spectrum(.202,.303), spectrum(.303,.405)
    if min(a[i], b[i]) < .4*after[i]:
        return None
    return _frequency(after, i, rate)


def _frequency(q, i, rate):
    frac = .5*(q[i-1]-q[i+1])/(q[i-1]+q[i+1]-2*q[i]+1.e-12)
    return float((i+np.clip(frac, -.5, .5))*rate/(rate//2))


def projected_lag(tape, template, reach, exclusion, hz, rate, harmonics):
    """Partial correlation, fitting varying amplitude and phase per lag."""
    n = len(template)
    t = (np.arange(n)-(n-1)/2)/rate
    tones = [hz, 2*hz] if harmonics else [hz]
    p = 2*np.pi*t[:,None]*np.asarray(tones)[None,:]
    basis = np.c_[np.sin(p),np.cos(p)]
    # A short tail alone cannot constrain the extra amplitude and phase
    # slopes. A constant complex gain preserves the runner-up separation.
    if n >= .100*rate:
        basis = np.c_[basis, basis*t[:,None]]
    q = np.linalg.qr(basis)[0]
    ref = template-q@(q.T@template)
    if (ref@ref) < max(1.e-12,.3*(template@template)):
        return None
    kernels = np.r_[ref[None,:],q.T][:,::-1]
    cov = fftconvolve(tape[None,:], kernels, mode="valid", axes=1)
    norm = np.r_[0.,np.cumsum(tape*tape)]
    full = norm[n:]-norm[:-n]
    energy = full-np.sum(cov[1:]**2, axis=0)
    score = cov[0]/np.sqrt(np.maximum(1.e-20,energy*(ref@ref)))
    top = int(score.argmax())
    if not 0 < top < 2*reach or energy[top] < max(n*1.e-9, .20*full[top]):
        return None
    rival = max(score[:max(0, top-exclusion)].max(initial=-1.),
                score[top+exclusion+1:].max(initial=-1.))
    return top-reach, float(score[top]), float(score[top]-rival)
