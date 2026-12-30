"""An alternative search for a dominant, decaying low-frequency attack.

Scan the complete subdivision. A short moving average favours the body
over the click. Only choose a direction for the search here. Every onset
time is re-estimated on the original stereo, without moving-average lag.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from . import onset_bass_profile as profile
from .onset_sweep_model import _tone


_VIEWS = ((7, .027, .021), (12, .030, .023), (18, .038, .019), (24, .034, .024))


def _integrals(x):
    l, r = x.T
    squares = np.column_stack((l*l, r*r, l*r))
    return np.vstack((np.zeros((1, 3)), np.cumsum(squares, axis=0)))


def _search(x, guide, half, rate, shift, *, contrast=False):
    margin = round(.038*rate)
    piece = x[guide-half-margin:guide+half+margin+1].astype(float)
    # For a second body, favour changes in direction over absolute energy.
    # The original seed and its veto remain unchanged in the primary pass.
    widths = (.0015, .014, .007) if contrast else (.001, .012, .005)
    smooth, before, after = [round(rate*d) for d in widths]
    sums = np.vstack((np.zeros((1, 2)), np.cumsum(piece, axis=0)))
    low = _integrals((sums[smooth:]-sums[:-smooth])/smooth)
    whole = _integrals(piece)
    hop = round(.000125*rate)
    t = np.arange(margin+shift, margin+2*half+1, hop)
    # No smoothing window crosses from the background into the foreground.
    l, r, b = ((low[t-smooth+1]-low[t-before])/(before-smooth+1)).T
    u, v, c = ((low[t+after-smooth+1]-low[t])/(after-smooth+1)).T
    eps = (l+r)*(.0002 if contrast else .003)+1.e-10
    l += eps
    r += eps
    det = l*r-b*b
    cross = r*u+l*v-2*b*c
    gain = (cross+np.sqrt(np.maximum(0, cross**2-4*det*(u*v-c*c))))/(2*det)
    angle = np.arctan2(2*(c-gain*b), u-v-gain*(l-r))*.5
    cos, sin = np.cos(angle), np.sin(angle)

    def power(left, right, middle):
        return np.maximum(1.e-12, left*cos**2+right*sin**2+2*middle*sin*cos)

    start = power(u, v, c)
    full = power(*((whole[t+after]-whole[t])/after).T)
    share = start/full
    if contrast:
        score = gain*np.minimum(1., share)**1.5
    else:
        tail = round(rate*.009)
        body = power(*((low[t+tail-smooth+1]-low[t])/(tail-smooth+1)).T)
        score = np.log(np.clip(gain, 1., 1.e4))*np.minimum(1., share)**1.5*(start*body)**.25
    separation = .010 if contrast else .006
    peaks = find_peaks(score, distance=round(separation*rate/hop))[0]
    if not len(peaks):
        return
    order = peaks[np.argsort(-score[peaks])]
    k = order[0]
    if gain[k] < (8 if contrast else 4) or share[k] < .70:
        return
    return dict(seed=int(t[k]+guide-half-margin), axis=float(angle[k]),
                score=float(score[k]), rival=float(score[order[1]]) if len(order) > 1 else 0.,
                gain=float(gain[k]), fraction=float(share[k]))


def repeated_body(x, guide, half, frame, at, params, rate):
    """Look for a second low-frequency attack obscured by the first decay.

    Determine only the two channel gains on the first 8 ms. Subtract the
    fitted sweep for the purpose of this veto, never from the audio being
    measured. A rival has to rise on two distinct scales at the same time.
    """
    dt = round(.00025*rate)
    marks = np.arange(guide-half, guide+half+1, dt)
    marks = marks[abs(marks-frame) > .010*rate]
    if not len(marks):
        return False

    count = round(.008*rate)
    margin = round(.012*rate)
    start, stop = guide-half-margin, guide+half+margin+1
    cut = frame-start
    residual = x[start:stop].astype(float)
    carrier = _tone((np.arange(stop-frame)+1+frame-at)*1000./rate, params)
    model = carrier[:count]
    gains = model@residual[cut:cut+count]/(model@model+1.e-10)
    residual[cut:] -= carrier[:, None]*gains
    t = marks-start
    rivals = np.ones(len(t), dtype=bool)

    def smooth_power(v, n):
        sums = np.vstack((np.zeros((1, 2)), np.cumsum(v, axis=0)))
        return np.sum(((sums[n:]-sums[:-n])/n)**2, axis=1)

    for filt, hold in ((.001, .008), (.002, .012)):
        n, width = round(filt*rate), round(hold*rate)
        power = smooth_power(residual, n)
        clock = np.r_[0., np.cumsum(power)]
        before = (clock[t-n+1]-clock[t-width])/(width-n+1)
        after = (clock[t+width-n+1]-clock[t])/(width-n+1)
        first = smooth_power(x[frame:frame+width].astype(float), n).mean()
        rivals &= (after > 2.5*(before+1.e-10)) & (after > .30*(first+1.e-10))
    return bool(rivals.any())


def _measure(x, guide, half, prior, rate, shift):
    seed = _search(x, guide, half, rate, shift)
    return profile.fit_group(x, guide, half, prior, rate, seed, _VIEWS, "low_body",
                             rival=repeated_body)


def low_contact(x, guide, width, prior, rate):
    """Use the same confidence and separation rules as the short predictor."""
    return profile.confirm(x, guide, width, prior, rate, _measure)
