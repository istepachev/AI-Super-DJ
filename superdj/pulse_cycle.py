"""Check local phase of recurring textures around unconfirmed beats.

A delay here is relative to another passage of this recording. It cannot
prove an absolute downbeat, an onset, or a kick. Do not turn the delays
into anchors or use them to satisfy any coverage threshold.
"""
from numbers import Integral

import numpy as np
from scipy.signal import butter, fftconvolve, sosfiltfilt


def _delay(x, y, radius, exclusion):
    """A unique wide-range correlation peak, with variable window power."""
    if len(y) != len(x)+2*radius:
        raise ValueError("Incomplete phase support")
    q = float(np.linalg.norm(x))
    if q*q < 1.e-12*len(x):
        return None
    v = np.r_[0., np.cumsum(y*y)]
    yy = np.sqrt(np.maximum(1.e-24, v[len(x):]-v[:-len(x)]))
    scores = fftconvolve(y, x[::-1], mode="valid")/(q*yy)
    k = int(scores.argmax())
    rivals = scores[np.abs(np.arange(len(scores))-k) > exclusion]
    peak = float(scores[k])
    margin = float(peak-rivals.max())
    if (k < exclusion or k > 2*radius-exclusion or yy[k]**2 < 1.e-12*len(x)
            or peak < .23 or margin < .12):
        return None
    return k-radius, peak, margin


def _agreement(x, y, rate):
    h = len(x)//2
    side, gap = round(rate*.115), round(rate*.008)
    radius, exclusion = round(.040*rate), round(.001*rate)
    views = []
    for a, b in ((h-side, h+side), (h-side, h-gap), (h+gap, h+side)):
        hit = _delay(x[a:b], y[a-radius:b+radius], radius, exclusion)
        if hit is None:
            return None
        views.append(hit)
    lags = [k for k, _, _ in views]
    if np.ptp(lags)*1.e6 > 250*rate:
        return None
    return dict(lag_samples=lags, interval_error_us=round(lags[0]*1.e6/rate, 3),
                correlation=round(min(v[1] for v in views), 6),
                margin=round(min(v[2] for v in views), 6))


def texture_phase(source, quarters, rate, *, beats_per_bar, examine=None):
    """Compare distinct passages without populating an empty position.

    Quarters are source frames, excluding the terminal boundary. A repeated
    texture must agree independently on both sides of a guide. A one-off
    accent or a low sinusoid alone must not supply a phase estimate.
    """
    if (not isinstance(rate, Integral) or not 16000 <= rate <= 192000
            or not isinstance(beats_per_bar, Integral) or beats_per_bar not in (3, 4)
            or source.ndim != 2 or source.shape[1] != 2 or source.dtype.kind != "f"):
        raise ValueError("Invalid stereo source, meter or rate")
    g = np.asarray(quarters)
    if (g.ndim != 1 or not 1 <= len(g) <= 256 or g.dtype.kind not in "iu"
            or g[0] < 0 or g[-1] >= len(source) or np.any(g[1:] <= g[:-1])
            or np.any(np.diff(g.astype(np.int64)) < .24*rate)):
        raise ValueError("Invalid texture clock")
    ids = list(range(len(g))) if examine is None else sorted(set(examine))
    if any(not isinstance(k, Integral) or isinstance(k, bool) or not 0 <= k < len(g)
           for k in ids):
        raise ValueError("Invalid requested beat")
    g = g.astype(np.int64)
    half = round(.170*rate)
    sos = butter(2, (1850, min(13900, .44*rate)), fs=rate, btype="bandpass", output="sos")
    fragments = {}

    def fragment(i):
        start = g[i]-half
        if start < 0 or g[i]+half > len(source):
            return None
        if i not in fragments:
            raw = source[start:g[i]+half].astype(float)
            if not np.isfinite(raw).all():
                raise ValueError("Invalid input signal")
            fragments[i] = sosfiltfilt(sos, raw.mean(axis=1))
        return fragments[i]

    steps = [beats_per_bar, 2*beats_per_bar, 4*beats_per_bar]
    if beats_per_bar == 4:
        steps += [2, 6]
    results = []
    for i in ids:
        x = fragment(i)
        matches = []
        for d in steps:
            for j in (i-d, i+d):
                if x is None or not 0 <= j < len(g):
                    continue
                y = fragment(j)
                if y is None:
                    continue
                proof = _agreement(x, y, rate)
                if proof:
                    matches.append(dict(reference=int(j), **proof))
        results.append(dict(beat=int(i), matches=matches))
    return dict(positions=results, scope="relative texture only, never evidence for an attack")
