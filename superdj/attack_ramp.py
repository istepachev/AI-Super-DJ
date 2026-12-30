"""Recover a short stereo rise with two resolved slope changes.

The louder corner may mark the end of the fade-in. Estimate both ends on
the sample clock, without preset ramp durations or centring on the grid.
The three derivative filters share a signal, so count them as one
measurement. Band-limited recordings may have no usable corners. A
positive result is only evidence for an audition, never for a beat by itself.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.signal import find_peaks


# Derivative order and background half-width in milliseconds. Use float64
# throughout: float32 differences of this order are not reliable.
VIEWS = ((28, 32), (34, 26), (40, 38))


@lru_cache(maxsize=32)
def _kernel(order):
    # Unit change of slope in the discrete time domain. Index zero is the
    # last sample of the old line. The first rising sample follows it.
    response = np.diff(np.maximum(np.arange(1-order, order, dtype=float), 0.), n=order)
    response /= response@response
    response.flags.writeable = False
    return response


def _corners(x, centre, rate, order, half_ms):
    width, radius = round(half_ms*rate/1000), round(.006*rate)
    if centre < width or centre+width > len(x):
        return
    y = np.diff(x[centre-width:centre+width].astype(float), n=order, axis=0)
    slope = np.column_stack([np.correlate(col, _kernel(order), "valid") for col in y.T])
    origin = width-order+1
    bg = np.vstack((slope[:origin-radius], slope[origin+radius:]))
    v, a = np.linalg.eigh(bg.T@bg/len(bg))
    whiten = a/np.sqrt(np.maximum(v, max(1.e-14, v[-1]*.00003)))
    power = np.linalg.norm(slope@whiten, axis=1)
    peaks = find_peaks(power, distance=max(1, round(.00016*rate)))[0]
    peaks = peaks[np.abs(peaks-origin) < radius]
    if len(peaks) < 2:
        return
    top = peaks[np.argsort(-power[peaks])[:3]]
    st, en = sorted(top[:2])
    if not round(.00022*rate) <= en-st <= round(.0035*rate):
        return
    second = power[top[1]]
    third = power[top[2]] if len(top) > 2 else 0.
    if second < 12. or second < 4*third:
        return
    outside = np.concatenate((power[:origin-radius], power[origin+radius:]))
    limit = np.percentile(outside, 99.9)
    gain = second/max(1.e-12, limit)
    if gain < 2.8:
        return
    knees = slope[[st, en]]
    length = np.linalg.norm(knees, axis=1)
    if min(length) < 1.e-5:
        return
    cosine = (knees[0]@knees[1])/np.prod(length)
    imbalance = np.linalg.norm((knees[0]+knees[1])@whiten)/sum(power[[st, en]])
    if cosine > -.97 or imbalance > .7:
        return
    return dict(order=order, half_ms=half_ms, frame=int(st)-origin+centre+1,
                end=int(en)-origin+centre+1, strength=float(second), gain=float(gain),
                dominance=float(second/max(1.e-12, third)), cosine=float(cosine),
                imbalance=float(imbalance), axis=(knees[0]/length[0]).tolist())


def _body(x, t, rate, axis):
    """Require audible growth on the same axis, not a click or a downward ramp."""
    length = round(.018*rate)
    pre, post = x[t-length:t]@axis, x[t:t+length]@axis
    mean_square = np.mean(post**2)
    if (mean_square <= 1.e-9 or mean_square < 3*np.mean(pre**2)
            or abs(np.mean(post)) > .4*np.sqrt(mean_square)):
        return
    win = np.hanning(length)
    bins = round(rate*.06)
    prior, body = np.abs(np.fft.rfft(np.stack((pre, post))*win, n=bins))**2
    i = int(np.argmax(body))
    frequency = i*rate/bins
    share = body[max(0, i-5):i+6].sum()/max(1.e-14, body.sum())
    growth = body[i]/max(1.e-14, prior[max(0, i-2):i+3].max())
    if not 40 <= frequency <= 1900 or share < .62 or growth < 12.:
        return
    return dict(frequency=frequency, share=float(share), growth=float(growth),
                energy_ratio=float(mean_square/max(1.e-14, np.mean(pre**2))))


def _measure(x, centre, rate, prior):
    views = []
    for order, width in VIEWS:
        v = _corners(x, centre, rate, order, width)
        if not v:
            return
        views.append(v)
    stamps = sorted(v["frame"] for v in views)
    ends = sorted(v["end"] for v in views)
    if (max(stamps[-1]-stamps[0], ends[-1]-ends[0])*20000 > rate
            or min(abs(k-prior) for k in stamps)*4000 <= rate
            or max(abs(k-prior) for k in stamps) > .0035*rate):
        return
    for v in views:
        if np.dot(v["axis"], views[0]["axis"]) < .97:
            return
        body = _body(x, v["frame"], rate, np.asarray(v["axis"]))
        if not body:
            return
        v["body"] = body
    frame = stamps.pop(1)
    return dict(method="slope_pair", frame=frame, end=ends[1], views=views,
                trials=[frame, *stamps])


def slope_pair(x, centre, rate, prior):
    """Check a previously measured position, with no synthetic fallback."""
    if prior is None or rate < 22050 or rate > 192000:
        return
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            return _measure(x, int(centre), int(rate), int(prior))
    except (np.linalg.LinAlgError, FloatingPointError):
        return
