"""Confirm a sharp low-frequency entry against a coloured stereo background.

A peak of the differentiated waveform can be either edge of a ramp.
Estimate the actual step from a filter trained strictly before the search
region. Require the predicted amplitude and direction to be present in
the unfiltered samples, and a sustained bass note on that same axis.
"""
from __future__ import annotations

import numpy as np

from .onset_sweep_model import _innovation
from .onset_timbre import _edge, _orders


def _response(x, at, rate, order, pre, axis):
    width, radius = round(pre*rate), round(.005*rate)
    block = x[at-width-order:at+radius+order].astype(float)
    obs, filt = _innovation(block, width-radius, order)
    obs = obs[width-radius:]
    # The causal filter weights are stored oldest first. Integrate in
    # reverse order to obtain the response to a unit step on each channel.
    kernel = np.cumsum(filt[::-1], axis=0).transpose(1, 0, 2).reshape(2, -1)
    view = np.lib.stride_tricks.sliding_window_view(obs, order+1, axis=0)
    view = view.transpose(0, 2, 1).reshape(len(view), -1)
    gram = kernel@kernel.T
    if np.linalg.cond(gram) > 1.e8:
        return
    vector = np.linalg.solve(gram, kernel@view.T).T
    z = np.linalg.norm(vector@kernel, axis=1)
    i = int(z.argmax())
    half = round(.00025*rate)
    other = float(np.max(np.r_[z[:max(0, i-half)], z[i+half+1:]]))
    magnitude = float(np.linalg.norm(vector[i]))
    if (z[i] < 8 or z[i] < 2*other or abs(i-radius)*20000 > rate or magnitude < 1.e-6):
        return
    ray = vector[i]/magnitude
    if abs(axis@ray) < .90:
        return
    return dict(order=order, frame=at+i-radius, peak=float(z[i]), rival=other,
                amplitude=magnitude, axis=ray.tolist(), cosine=float(axis@ray))


def _bass(x, at, rate, axis, ms):
    pre = x[at-round(ms*.001*rate):at].astype(float)
    ref = pre[:-round(.0025*rate)]
    val, vec = np.linalg.eigh(ref.T@ref/len(ref))
    ray = vec@((vec.T@axis)/np.maximum(val, max(1.e-12, val[-1]*.001)))
    ray /= np.linalg.norm(ray)
    length = round(.018*rate)
    wave = x[at:at+length]@ray
    normal = max(1.e-12, np.mean((pre@ray)**2))
    peakpower = np.mean(wave**2)
    if peakpower < max(1.e-8, 2*normal):
        return
    spec = np.abs(np.fft.rfft((wave-wave.mean())*np.hanning(length), n=round(rate*.10)))**2
    k = int(spec.argmax())
    share = float(spec[max(0, k-8):k+9].sum()/max(spec.sum(), 1.e-14))
    if not 35 <= k*10 <= 240 or share < .50:
        return
    # The first sustained excursion must follow the observed step.
    polarity = [float(np.mean(wave[:round(rate*t)])/normal**.5) for t in (.0004, .001, .002)]
    power = [float(np.mean(wave[:round(rate*t)]**2)/normal) for t in (.001, .003, .005, .009)]
    if min(polarity) <= 0 or max(polarity) < 2. or max(power) < 6. or min(power) < 1.5:
        return
    return dict(ms=ms, axis=ray.tolist(), hz=k*10, concentration=share, polarity=polarity,
                increase=power, energy=float(peakpower/normal))


def _measure(x, guide, width, prior, rate):
    radius = min(width//2, round(.085*rate))
    start, stop = guide-radius+1, guide+radius
    if (radius < rate*.010 or start < round(.043*rate) or
            stop+round(.020*rate) > len(x) or
            not np.isfinite(x[start-round(.043*rate):stop+round(.020*rate)]).all()):
        return
    edges = []
    for order in _orders(rate):
        edge = _edge(x, start, stop, rate, order)
        if edge is None:
            return
        edges.append(edge)
    at = edges[1]["frame"]
    if ((prior is not None and not rate/4000 < abs(at-prior) <= .003*rate) or
            any(abs(v["frame"]-at)*20000 > rate for v in edges)):
        return
    axis = np.asarray(edges[1]["axis"])
    return confirm_step(x, guide, width, prior, rate, at, edges, axis)


def confirm_step(x, guide, width, prior, rate, at, edges, axis):
    """Use only the neighbourhood of an independently located candidate."""
    radius = min(width//2, round(.085*rate))
    start, stop = guide-radius+1, guide+radius
    views = []
    for tp, pre in ((6, .024), (14, .034), (26, .040)):
        view = _response(x, at, rate, max(4, round(tp*rate/48000)), pre, axis)
        if view is None:
            return
        views.append(view)
    rays = np.array([v["axis"] for v in views])
    amplitudes = [v["amplitude"] for v in views]
    if (rays@rays.T).min() < .98 or max(amplitudes) > 1.4*min(amplitudes):
        return
    frame = sorted(v["frame"] for v in views)[1]
    trials = [v["frame"] for v in views+edges]
    if (not all(start <= n < stop for n in trials) or
            (prior is not None and not all(rate/4000 < abs(n-prior) <= .003*rate for n in trials))):
        return
    ray = rays.mean(axis=0)
    ray /= np.linalg.norm(ray)
    level = float(np.mean((x[frame:frame+round(.005*rate)]@ray)**2)**.5)
    jump = float((x[frame].astype(float)-x[frame-1])@ray)
    if min(amplitudes) < .075*level or not .5*max(amplitudes) < jump < 2*min(amplitudes):
        return
    bodies = []
    for ms in (20, 25, 30):
        body = _bass(x, frame, rate, ray, ms)
        if body is None:
            return
        bodies.append(body)
    hz = [b["hz"] for b in bodies]
    if max(hz)-min(hz) > 20:
        return
    return dict(method="bass_step", frame=frame, trials=trials, edges=edges, views=views,
                bodies=bodies, jump=jump, level=level, advisory_only=True)


def bass_step(x, guide, width, prior, rate):
    """Offer a listening position only. Never assign a beat or move a protected point."""
    if (not 32000 <= rate <= 96000 or x.ndim != 2 or x.shape[1] != 2 or
            (prior is not None and 2*abs(prior-guide) >= width)):
        return
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            return _measure(x, guide, width, prior, rate)
    except (np.linalg.LinAlgError, FloatingPointError):
        return
