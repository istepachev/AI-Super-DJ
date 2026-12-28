"""Test masked attacks against stereo waveforms when the loudest crest is late."""
from itertools import combinations

import numpy as np
from scipy import fft
from scipy.signal import fftconvolve, hilbert

from .pulse_projection import verify_tone


def _match(x, y, t, rate, foot, duration):
    reach = round(.022*rate)
    r = round(foot*rate)
    block = round(.055*rate)
    prior = t-round(.002*rate)
    before = round(.0017*rate)
    n = round(duration*rate)
    extent = reach+before
    pad = round(.061*rate)
    z = fft.next_fast_len(2*pad)
    tap = np.hanning(r)
    width = min(round(.005*rate), n//3)
    win = np.ones(n+before)
    win[-width:] = np.cos(.5*np.pi*np.arange(width)/width)**2
    win[:before] = np.sin(.5*np.pi*np.arange(before)/before)**2

    def power(music):
        quiet = music[prior-block:prior].astype(float)
        short = np.stack([quiet[i:i+r] for i in range(len(quiet)-r, -1, -max(1,r//3))])
        spect = fft.rfft(short*tap[None, :, None], n=z, axis=1, workers=1)
        return np.einsum("mki,mkj->kij", spect, spect.conj())/(len(spect)*tap.dot(tap))

    cov = power(x)
    energy = cov[:, 0, 0].real+cov[:, 1, 1].real
    cov[:, (0, 1), (0, 1)] += (.008*energy+1.e-4*energy.mean()+1.e-9)[:, None]
    # Exclude frequencies where the isolated attack is indistinguishable
    # from its own preceding noise. Estimate the weights before comparing.
    B = fft.rfft(y[t-before:t+n]*win[:, None], n=z, axis=0, workers=1)
    peak = np.sum(np.abs(B)**2, axis=1)
    chance = np.trace(power(y), axis1=1, axis2=2).real*(win@win)
    keep = np.clip((peak-2.5*chance)/(peak+.007*peak.max()+1.e-16), 0, 1)
    span = np.ones(2*pad)
    edge = round(.008*rate)
    span[:edge] = span[-edge:][::-1] = np.sin(np.pi*.5*np.arange(edge)/edge)**2
    # Inverse square root of the Hermitian 2x2 covariance, per bin.
    a, b, d = cov[:, 0, 0].real, cov[:, 0, 1], cov[:, 1, 1].real
    det = np.sqrt(np.maximum(a*d-abs(b)**2, 1.e-24))
    gain = np.sqrt(keep)/(np.sqrt(a+d+2*det)*det)

    def whiten(s):
        raw = fft.rfft(s[t-pad:t+pad]*span[:, None], n=z, axis=0, workers=1)
        left = ((d+det)*raw[:, 0]-b*raw[:, 1])*gain
        right = ((a+det)*raw[:, 1]-b.conj()*raw[:, 0])*gain
        return fft.irfft(np.stack((left, right), axis=1), n=z, axis=0, workers=1)

    A = whiten(x)[pad-extent:pad+n+reach]
    B = whiten(y)[pad-before:pad+n]

    def correlate(p, q):
        return fftconvolve(p, q[::-1], mode='valid', axes=0).sum(axis=1)

    dot = correlate(A, B*win[:, None])
    power_x = correlate(A*A, np.broadcast_to(win[:, None], B.shape))
    normal = (B**2*win[:, None]).sum()
    if normal < 1.e-6:
        return
    score = dot/np.sqrt(np.maximum(0., power_x)*normal+1.e-16)
    p = int(score.argmax())
    other = np.abs(np.arange(len(score))-p) > round(.001*rate)
    gap = float(score[p]-score[other].max())
    level = float(dot[p]/normal)
    if (abs(p-reach)*1.e6 > 250*rate or score[p] < .86 or gap < .005
            or not .35 <= level <= 2.4):
        return
    proof = dict(lag=p-reach, corr=float(score[p]), gain=level, gap=gap,
                 window_ms=duration*1000)
    # A high carrier may repeat several times inside the timing allowance.
    # Require the envelope itself to arrive on time, even at a strong crest.
    if peak.argmax()*rate >= 1800*z:
        width = round(.002*rate)
        envelope = abs(hilbert(score))
        lag = int(envelope[reach-width:reach+width+1].argmax())-width
        if abs(lag)*1.e6 > 250*rate:
            return
        proof["envelope_lag"] = lag
    return proof


def contrast(y, t, rate):
    """Measure a fresh attack. A guide in silence or sustain is not an event."""
    if t < round(.061*rate) or t+round(.061*rate) > len(y):
        return
    body = y[t:t+round(.009*rate)].astype(float)
    quiet = y[t-round(.023*rate):t-round(.0004*rate)].astype(float)
    energy = np.mean(body*body)
    if np.max(np.abs(body)) < .003 or energy < 1.e-6:
        return
    increase = float(10*np.log10(energy/max(1.e-12, np.mean(quiet*quiet))))
    if increase >= 15.:
        return increase


def confirm(x, y, t, rate):
    """Find a common onset, without snapping the search to a prescribed lag."""
    if contrast(y, t, rate) is None or t+round(.061*rate) > len(x):
        return
    try:
        tonal = verify_tone(x, y, t, rate)
        if tonal:
            return tonal
    except np.linalg.LinAlgError:
        pass
    observations = []
    for choice in ((.013, .011), (.021, .022), (.009, .030)):
        proof = _match(x, y, t, rate, *choice)
        if proof:
            observations.append(proof)
    for a, b in combinations(observations, 2):
        if abs(a["lag"]-b["lag"])*1.e6 <= 100*rate:
            return dict(method="spectral_coherence", matches=[a, b])
