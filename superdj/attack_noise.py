"""Separate a sustained treble attack from an earlier stereo precursor.

The first contact can be part of a different instrument. Preserve it in
the calling record. This measures a later *listening* position, never a
replacement beat. Every filter has to see sustained, new energy, and a
change point stable under two independent variance caps. A single loud
spike, a continuous ringing note or two comparable fronts are ambiguous.
"""
from __future__ import annotations

import numpy as np


def _change(trace, peak, rate, cap, low, high):
    limit = min(cap, high/low)
    # Twice the log-likelihood ratio for a change in noise energy. Limit
    # leverage per observation so that a single click cannot set the time.
    width = round(.0011*rate)
    segment = trace[peak-width:peak+width]
    weight = np.log(limit)
    costs = np.minimum(segment**2*((limit-1)/high), 12*weight)-weight
    curve = np.r_[0., np.cumsum(costs)]
    best = int(np.argmin(curve))
    if not 0 < best < len(segment):
        return
    at = peak-width+best
    flash = trace[at:at+round(.00035*rate)]**2
    mean = float(np.mean(flash))
    if mean < .10*high or np.max(flash) > mean*min(10, .7*len(flash)):
        return
    return at


def _measure(raw, origin, rate, order):
    y = np.diff(raw, n=order, axis=0)
    centre = origin-(order+1)//2
    width = round(.009*rate)
    shifts = np.arange(centre-width, centre+width)
    power = np.r_[0., np.cumsum(np.sum(y*y, axis=1))]

    def energy(left, right):
        a, b = round(left*rate), round(right*rate)
        return (power[shifts+b]-power[shifts+a])/(b-a)

    floor = energy(-.0048, -.00015)
    stable = np.minimum.reduce([energy(.0001, .0014), energy(.0014, .0032),
                                energy(.0032, .0045)])
    score = stable/(floor+1.e-10)
    take = int(np.argmax(score))
    peak = int(shifts[take])
    if take in (0, len(score)-1) or score[take] < 16:
        return
    other = float(np.max(score[np.abs(shifts-peak) > .0022*rate]))
    dominance = float(score[take]/max(1., other))
    if dominance < 3:
        return
    body = y[peak+round(.00025*rate):peak+round(.0037*rate)]
    _, axes = np.linalg.eigh(body.T@body)
    trace = y@axes[:, -1]
    lead = trace[peak-round(.0048*rate):peak-round(.0015*rate)]
    low = max(1.e-12, float(np.mean(lead**2)))
    high = float(np.mean((body@axes[:, -1])**2))
    if high < max(1.e-7, 25*low):
        return
    out = []
    for cap in (35, 60):
        start = _change(trace, peak, rate, cap, low, high)
        if start is None:
            return
        out.append(dict(order=order, cap=cap, offset=int(start-centre),
                        contrast=float(score[take]), dominance=dominance,
                        strength=high/low))
    return out


def _stronger(x, prior, at, rate):
    """Reject tails that are already active between the two markers.

    Use the covariance of both channels before the precursor. Do not rely
    on a mono projection, which can hide opposite-polarity attacks.
    """
    pre = round(.005*rate)
    stop = round(.0005*rate)
    raw = x[prior-pre:at+stop].astype(float)
    obs = []
    for order in (1, 2, 4):
        v = np.diff(raw, n=order, axis=0)
        left = pre-order
        right = len(v)-stop
        background = v[:left-round(.0004*rate)]
        w, axes = np.linalg.eigh(background.T@background/len(background))
        scale = np.maximum(w, max(2.e-4*w[-1], 1.e-10))
        z = v@(axes/np.sqrt(scale))
        power = np.sum(z*z, axis=1)*.5
        earlier = power[left-round(.0002*rate):left+round(.0003*rate)]
        bridge = power[left+round(.0001*rate):right-round(.00006*rate)]
        if len(bridge) < 3:
            return
        before = max(1., float(np.mean(earlier)), float(np.mean(bridge)))
        ratio = float(np.mean(power[right:])/before)
        if ratio < 20:
            return
        obs.append(ratio)
    return obs


def noise_boundary(x, anchor, rate, prior):
    """Locate a new broadband component near a measured stereo precursor."""
    if prior is None or min(anchor, prior) < round(.015*rate):
        return
    pre, post = round(.015*rate), round(.014*rate)
    if rate < 22050 or anchor+post > len(x):
        return
    raw = x[anchor-pre:anchor+post].astype(float)
    if not np.all(np.isfinite(raw)):
        return
    views = []
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            for order in (1, 2, 4):
                terms = _measure(raw, pre, rate, order)
                if not terms:
                    return
                for item in terms:
                    item["frame"] = int(anchor+item.pop("offset"))
                    views.append(item)
            trials = sorted(v["frame"] for v in views)
            if ((trials[-1]-trials[0])*4000 > rate or trials[0]-prior < .00065*rate
                    or trials[-1]-prior > .008*rate):
                return
            # Select an observed sample, not the midpoint of two estimates.
            t = trials.pop(len(trials)//2)
            ratios = _stronger(x, prior, t, rate)
            if ratios:
                return dict(frame=t, method="noise_boundary", trials=[t, *trials],
                            views=views, gains=ratios)
    except (np.linalg.LinAlgError, FloatingPointError):
        return
