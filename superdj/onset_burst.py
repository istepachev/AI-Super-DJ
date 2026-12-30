"""An earlier noise rise inside one ongoing attack, for listening only.

Fit the start and duration of the entire rise under two independent
difference orders. Verify its stereo direction directly on a third order.
Neither the beat phase nor an expected timestamp enters the fit.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy import fft


def _seed(pcm, guide, radius, rate, order):
    """Scan both channels for a sustained increase with no comparable rival."""
    h = round(rate*.013)
    part = pcm[guide-radius-h-order:guide+radius+h].astype(float)
    v = np.diff(part, n=order, axis=0)
    base = np.r_[0., np.cumsum(np.sum(v*v, axis=1))]

    def energy(left, right):
        a, b = (round(t*rate*.001) for t in (left, right))
        return (base[h+b:h+2*radius+b]-base[h+a:h+2*radius+a])/(b-a)

    floor = np.maximum(energy(-6.5, -.05), energy(-11., -5.5)*.10)
    stable = np.minimum.reduce([energy(.4, 1.9), energy(1.9, 3.8), energy(3.8, 5.4)])
    scores = stable/np.maximum(floor, 1.e-10)
    k = int(scores.argmax())
    if not k or k == len(stable)-1 or scores[k] < 6 or stable[k] < 1.e-9:
        return
    rad = round(.003*rate)
    rival = max(1., scores[:max(0, k-rad)].max(initial=0.), scores[k+rad:].max(initial=0.))
    if scores[k] < 3*rival:
        return

    def view(left, right):
        return v[k+h+round(left*rate*.001):k+h+round(right*rate*.001)]

    before, aft = view(-8., -2.), view(1.45, 5.7)
    noise, c = np.linalg.eigh(before.T@before/len(before))
    matrix = c/np.sqrt(np.maximum(noise, max(1.e-12, noise[-1]*.015)))
    y = aft@matrix
    strength, basis = np.linalg.eigh(y.T@y/len(y))
    if strength[-1] < 8:
        return
    direction = matrix@basis[:, -1]
    direction /= np.linalg.norm(direction)
    mid = view(.5, 6.4)@direction
    full = abs(fft.rfft(mid*np.hanning(len(mid)), workers=1))**2
    high = full[fft.rfftfreq(len(mid), 1./rate) > 2250]
    q = high/max(1.e-24, high.sum())
    entropy = float(-np.log(max(1.e-24, np.dot(q, q)))/np.log(len(q)))
    if entropy < .58 or high.sum() < .5*full.sum():
        return
    return dict(seed=int(guide-radius+k), strength=float(scores[k]),
                margin=float(scores[k]/rival), order=order, entropy=entropy), direction


@lru_cache(maxsize=6)
def _profiles(rate, order):
    """Variance of a differentiated ramp in the original sample clock."""
    h, r = round(.0025*rate), round(.0017*rate)
    stamps = np.arange(-h-r, 2*h+r)
    lengths = np.r_[1., np.geomspace(max(2, rate*.00004), rate*.0031, 24)]
    growth = np.clip((stamps+1)/lengths[:, None], 0., 1.)**2
    weights = np.square(np.array([math.comb(order, v) for v in range(order+1)], dtype=float))
    weights /= weights.sum()
    blurred = sum(t*np.roll(growth, i, axis=1) for i, t in enumerate(weights))
    blurred[:, :order] = 0
    return h, r, lengths, blurred


def variance_fit(y, half, at, scale, rate, order):
    """Build the same integer-origin likelihood surface for one projection."""
    h, r, lengths, growth = _profiles(rate, order)
    tape = y[half-h:half+2*h]**2
    shifts = np.arange(-r, r+1)

    def pick(level, background):
        variance = background+scale*level*growth
        sums = np.c_[np.zeros(len(lengths)), np.cumsum(np.log(variance), axis=1)]
        cost = sums[:, len(tape):]-sums[:, :-len(tape)]
        cost += np.lib.stride_tricks.sliding_window_view(1./variance, len(tape), axis=1)@tape
        i, j = np.unravel_index(cost.argmin(), cost.shape)
        shift = int(r-j)
        alternative = cost[:, abs(shifts+shift)*4000 > rate]
        gap = float(alternative.min()-cost[i, j])
        return dict(frame=at+shift, duration=float(lengths[i]), gap=gap,
                    scale=float(level), floor=float(background), boundary=abs(shift) == r)

    return pick, lengths[-1]


def _fit(pcm, seed, axis, rate):
    order, at = seed["order"], seed["seed"]
    half = round(.011*rate)
    y = np.diff(pcm[at-half-order:at+half].astype(float)@axis, n=order)
    pre = y[half-round(rate*.006):half-round(rate*.002)]
    post = y[half+round(rate*.00145):half+round(rate*.0048)]
    floor = max(np.mean(pre**2), np.median(pre**2)*1.5, 1.e-12)
    scale = np.mean(post**2)-floor
    if scale < 24*floor:
        return
    pick, limit = variance_fit(y, half, at, scale, rate, order)
    loc = pick(1.45, floor)["frame"]-at+half
    observed = y[loc:loc+round(.004*rate)]
    if np.max(abs(observed))**2 > 25*np.mean(observed**2):
        return
    recent = y[loc-round(rate*.0014):loc-round(rate*.00009)]
    early = y[loc-round(rate*.0045):loc-round(rate*.00135)]
    near = max(np.mean(recent**2), np.mean(early**2)*.10, np.median(recent**2)*1.75, 1.e-12)
    fits = []
    for background in (floor, near, max(near, floor, scale*.000025)):
        for level in (1.1, 1.8):
            view = pick(level, background)
            if (view["boundary"] or view["gap"] < 8 or
                    not rate*.0002 <= view["duration"] < limit):
                return
            fits.append(view)
    return dict(**seed, fits=fits)


def _sustained(pcm, at, prior, rate):
    """Require the new sound to continue all the way through the older mark."""
    n = round(.007*rate)
    stop = max(at+n, prior+round(.0016*rate))
    if at-n-3 < 0 or stop > len(pcm):
        return
    delta = np.diff(pcm[at-n-3:stop].astype(float), n=3, axis=0)
    body = delta[n+round(.0017*rate):n+round(.005*rate)]
    v, basis = np.linalg.eigh(body.T@body/len(body))
    if v[-1] < 1000*max(1.e-12, v[0]):
        return
    side, out = (delta@basis).T
    pre = out[n-round(.006*rate):n-round(.00025*rate)]
    floor = max(np.mean(pre**2), np.mean(pre[-round(.001*rate):]**2), 1.e-12)
    span = round(.00016*rate)
    # The first block can be inaudible at the foot of a ramp. All five
    # following blocks must stand clear of both background and leakage.
    front = slice(n+span, n+span*6)
    per = np.mean(out[front].reshape(5, span)**2, axis=1)
    leak = np.mean(side[front].reshape(5, span)**2, axis=1)
    if np.any(per < 10*np.maximum(floor, leak)):
        return
    step = round(.0008*rate)
    ratios = []
    for i in range(n+6*span, len(side)-step+1, step):
        axis_power = float(np.mean(out[i:i+step]**2))
        side_power = float(np.mean(side[i:i+step]**2))
        ratio = axis_power/max(1.e-12, side_power)
        if ratio < 100 or axis_power < 10*floor:
            return
        ratios.append(ratio)
    return dict(contrast=float(v[-1]/max(1.e-12, v[0])), floor=float(floor),
                attack=per.tolist(), leakage=leak.tolist(), continuation=ratios)


def noise_start(pcm, guide, width, prior, rate):
    """Only revisit an existing, later marker in this same short attack."""
    if prior is None or not 32000 <= rate <= 96000:
        return
    radius = min(width//2, round(.085*rate))
    if (radius < round(rate*.005) or guide-radius-round(rate*.013)-4 < 0 or
            guide+radius+round(rate*.013) > len(pcm) or 2*abs(prior-guide) >= width):
        return
    views, times = [], []
    try:
        for order in (2, 4):
            seed = _seed(pcm, guide, radius, rate, order)
            if not seed or not -.0017*rate <= prior-seed[0]["seed"] <= .0117*rate:
                return
            view = _fit(pcm, *seed, rate)
            if view is None:
                return
            views.append(view)
            times.extend(p["frame"] for p in view["fits"])
        if (abs(views[1]["seed"]-views[0]["seed"]) > .003*rate or
                (max(times)-min(times))*4000 > rate or
                not all(abs(t-guide) < radius for t in times)):
            return
        at = sorted(times)[len(times)//2]
        if not .00025*rate < prior-at <= .010*rate:
            return
        check = _sustained(pcm, at, prior, rate)
        if check:
            return dict(method="noise_rise", frame=at, views=views, trials=times,
                        stereo=check, advisory_only=True)
    except (np.linalg.LinAlgError, FloatingPointError):
        return
