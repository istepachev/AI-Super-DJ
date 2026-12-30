"""A directional, broadband burst that competes with a quieter precursor.

Search the entire subdivision before consulting the older mark. An event
must remain dominant across distinct difference filters, short-time noise
estimates and *both* the principal stereo axis and a noise-whitened axis.
This only supplies a listening focus. The original observation survives.
"""
from __future__ import annotations

import numpy as np
from scipy import fft

from .onset_burst import variance_fit
from .onset_profile import checked_cell


def _search(x, guide, half, rate, order):
    n = round(.013*rate)
    segment = x[guide-half-n-order:guide+half+n+1].astype(float)
    v = np.diff(segment, n=order, axis=0)
    total = np.r_[0., np.cumsum(np.sum(v*v, axis=1))]

    def energy(left, right):
        i, j = (n+round(.001*rate*d) for d in (left, right))
        return (total[j:j+2*half+1]-total[i:i+2*half+1])/(j-i)

    # Contrast on its own often favours a very quiet edge before the
    # attack. Require energy throughout the body as well as a clear rise.
    stable = np.minimum.reduce([energy(.65, 2.4), energy(2.4, 4.2), energy(4.2, 6.)])
    floor = np.maximum(energy(-4., -.08), energy(-9., -4.)*.1)
    ratio = stable/np.maximum(floor, 1.e-10)
    score = np.sqrt(np.clip(ratio, 0., 5000.))*stable
    k = int(score.argmax())
    if not 0 < k < 2*half or ratio[k] < 40 or stable[k] < 1.e-8:
        return
    radius = round(.006*rate)
    rival = max(score[:max(0, k-radius)].max(initial=0.), score[k+radius:].max(initial=0.))
    if score[k] < 3*rival:
        return
    # A second burst over a fading tail has a higher local floor than the
    # first. Compare their sustained energy directly, without allowing the
    # first strike's exceptionally quiet background to hide the second.
    distant = abs(np.arange(len(stable))-k) > round(.008*rate)
    power = energy(.2, 5.)
    jump = power-energy(-5., -.2)
    if np.any(distant & (((stable-floor) >= .3*stable[k]) | (jump >= .4*power[k]))):
        return

    def block(a, b):
        return v[k+n+round(.001*rate*a):k+n+round(.001*rate*b)]

    def axes(q):
        return np.linalg.eigh(q.T@q/len(q))

    # Require the spatial direction to survive into a second,
    # non-overlapping window after the onset.
    body = block(1.75, 6.6)
    p, vectors = axes(body)
    q, continuation = axes(block(6.6, 10.6))
    main = vectors[:, -1]
    strength = float(p[1]/max(p[0], 1.e-12))
    sustain = float(q[1]/max(q[0], 1.e-12))
    alignment = abs(float(main@continuation[:, -1]))
    persistence = float(q[1]/max(p[1], 1.e-12))
    if strength < 100 or sustain < 40 or alignment < .98 or not .06 <= persistence <= 2.:
        return
    bg, space = axes(block(-9., -1.6))
    whitening = space/np.sqrt(np.maximum(bg, max(1.e-10, bg[-1]*.015)))
    relative, direction = axes(body@whitening)
    if relative[-1] < 48:
        return
    beam = whitening@direction[:, -1]
    beam /= np.linalg.norm(beam)
    trace = body@main
    power = abs(fft.rfft(trace*np.hanning(len(trace)), workers=1))**2
    high = power[fft.rfftfreq(len(trace), 1./rate) > 3500]
    levels = high/max(1.e-23, high.sum())
    entropy = float(-np.log(max(1.e-24, levels@levels))/np.log(len(levels)))
    if entropy < .58 or high.sum() < .8*power.sum():
        return
    support = dict(seed=guide-half+k, order=order, contrast=float(ratio[k]),
                   margin=float(score[k]/max(rival, 1.e-12)), spatial=strength,
                   sustain=sustain, alignment=alignment, persistence=persistence,
                   rise=float(relative[-1]), entropy=entropy)
    return support, main, beam


def _fit(x, seed, axis, rate):
    at = seed["seed"]+round(.00075*rate)
    order = seed["order"]
    n = round(.011*rate)
    trace = np.diff(x[at-n-order:at+n].astype(float)@axis, n=order)
    before = trace[n-round(.0065*rate):n-round(.0015*rate)]
    body = trace[n+round(.0023*rate):n+round(.0057*rate)]
    floor = max(np.mean(before**2), np.median(before**2)*1.5, 1.e-12)
    scale = np.mean(body**2)-floor
    if scale < 24*floor:
        return
    pick, _ = variance_fit(trace, n, at, scale, rate, order)
    centre = n+pick(1.3, floor)["frame"]-at
    local = trace[centre-round(.0014*rate):centre-round(.000105*rate)]
    nearby = max(np.mean(local**2), np.median(local**2)*1.75, floor*.10, 1.e-12)
    fits = [pick(level, base) for level in (1., 1.65) for base in (floor, nearby)]
    if any(v["gap"] < 8 or v["boundary"] or v["duration"] >= rate*.003 for v in fits):
        return
    return fits


def _body(x, frame, prior, rate):
    """Distinguish a broadband arrival from a quiet high-frequency layer.

    Require high-frequency energy throughout three adjacent blocks. A
    separate later instrument much quieter than the original contact is
    insufficient even if it is more directional than the foreground.
    """
    contrasts = []
    for left, right in ((.0005, .0035), (.0035, .007), (.007, .010)):
        y = x[frame+round(left*rate)-3:frame+round(right*rate)].astype(float)
        power = np.mean(y[3:]**2)
        high = np.mean(np.diff(y, n=3, axis=0)**2)
        contrasts.append(float(high/max(1.e-12, power)))
    if min(contrasts) < 1.:
        return

    def energy(t):
        return np.mean(x[t:t+round(.008*rate)].astype(float)**2)

    relative = float(energy(frame)/max(1.e-12, energy(prior)))
    if relative < .25:
        return
    return dict(high_power=contrasts, relative=relative)


def _locate(x, guide, half, prior, rate):
    searches, trials = [], []
    for order in (5, 4, 7):
        result = _search(x, guide, half, rate, order)
        if result is None:
            return
        seed, *axes = result
        if searches and abs(seed["seed"]-searches[0]["seed"]) > .001*rate:
            return
        fits = []
        for axis in axes:
            estimates = _fit(x, seed, axis, rate)
            if not estimates:
                return
            for v in estimates:
                at = v["frame"]
                if abs(at-guide) > half or (at-prior)*2000 <= rate:
                    return
                trials.append(at)
            if (max(trials)-min(trials))*4000 > rate:
                return
            fits.append(estimates)
        searches.append(dict(seed, fits=fits))
    frame = sorted(trials)[len(trials)//2]
    body = _body(x, frame, prior, rate)
    if body is None:
        return
    return dict(method="directional_burst", frame=frame, body=body,
                trials=trials, views=searches, advisory_only=True)


def directional_burst(x, guide, width, prior, rate):
    """Offer a new time only when all 24 observations clearly follow the old one."""
    cell = checked_cell(x, guide, width, prior, rate)
    if cell is None or prior is None:
        return
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            return _locate(x, *cell)
    except (np.linalg.LinAlgError, FloatingPointError):
        return
