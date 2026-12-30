"""Cross-check a low-frequency attack on two complementary stereo projections.

A displaced oscillator, a noise burst and the first crest of the bass can
fall in the same interval. Recover the rising slope only when a time-domain
fit and a frequency-weighted two-channel fit give the same leading sample
range at multiple starts. This is a listening recommendation, not a label.
"""
from __future__ import annotations

import numpy as np
from scipy import fft

from .pulse_spectral import difference_fit, stereo_fit


def _activity(x, t, rate):
    pre, post = round(.012*rate), round(.018*rate)
    if t < round(.058*rate) or t+post >= len(x):
        return
    raw = x[t-pre:t+post].astype(float)
    earlier = raw[:pre-round(.002*rate)]
    first = raw[pre:pre+round(.007*rate)]
    later = raw[pre+round(.009*rate):]
    v, q = np.linalg.eigh(earlier.T@earlier/len(earlier))
    action = q/np.sqrt(np.maximum(v, max(1e-10, v[-1]*.02)))
    front = first@action
    power, axes = np.linalg.eigh(front.T@front/len(front))
    if power[-1] < 7 or np.mean(first**2) < 1.e-9:
        return
    ray = action@axes[:, -1]

    def best(s):
        p = abs(fft.rfft(s-np.mean(s), n=rate//10, workers=1))**2
        peak = int(p.argmax())
        return peak*10, float(p[max(0, peak-12):peak+13].sum()/(1e-12+p.sum()))

    hz, pure = best(raw[pre:]@ray)
    if not (40 <= hz < 250 and pure > .78):
        return
    hi, early = best(first@ray)
    lo, late = best(later@ray)
    if not (lo < hi and early > .73 and late > .45):
        return
    return dict(hz=hz, leading=hi, following=lo, purity=pure, change=float(power[-1]))


def _robust(source, t, rate, prior):
    activity = _activity(source, t, rate)
    if not activity:
        return
    hz = activity["hz"]
    seed = difference_fit(source, t, rate, hz)
    if not seed or seed["residual"] > .085 or seed["sensitivity_us"] > 85:
        return
    at = seed["frame"]
    if abs(at-t) > .002*rate or (prior is not None and abs(at-prior)*5000 < rate):
        return
    if at < round(.057*rate) or at+round(.017*rate) > len(source):
        return
    # Move the observation start back to test earlier baselines. Do not
    # move it into the attack when estimating the background covariance.
    step = max(1, round(.000375*rate))
    trials, views = [at], []
    for shift in (-2*step, -step, 0):
        temporal = difference_fit(source, at+shift, rate, hz)
        if not temporal or temporal["residual"] > .085 or temporal["sensitivity_us"] > 85:
            return
        spectral = stereo_fit(source, at+shift, rate, floor_ratio=.035)
        if not spectral or spectral["residual"] > .6 or spectral["sensitivity_us"] > 125:
            return
        views.append(dict(shift=shift, floor_ratio=.035, difference=temporal, stereo=spectral))
        trials.extend([temporal["frame"], spectral["frame"]])
    if (max(trials)-min(trials))*8000 > rate:
        return
    if prior is not None and min(abs(v-prior) for v in trials)*5000 < rate:
        return
    if prior is None and (activity["change"] < 15 or
                          any(v["stereo"]["residual"] > .10 for v in views)):
        return
    frame = sorted(trials)[len(trials)//2]
    trials.remove(frame)
    return dict(frame=frame, trials=[frame, *trials], method="bass_slope", activity=activity,
                seed=seed, views=views)


def bass_slope(source, t, rate, prior):
    """Keep ambiguous, clipped and ill-conditioned measurements unresolved."""
    try:
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            return _robust(source, int(t), rate, prior)
    except (np.linalg.LinAlgError, FloatingPointError):
        return None
