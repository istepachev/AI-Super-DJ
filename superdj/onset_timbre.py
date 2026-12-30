"""Audit an isolated change of slope against the sound that follows it.

A hard corner can be the beginning *or* the end of a short fade. Locate
it over an entire subdivision, then fit the two-channel carrier with a
different model of the background on either side of the estimate. Nothing
here supplies a drum vote or replaces the primary or manual timing.
"""
from __future__ import annotations

import numpy as np
from scipy import fft
from scipy.signal import find_peaks

from .attack_ramp import _kernel
from .onset_polarity import predicted_corner
from .pulse_spectral import difference_fit, stereo_fit


def _orders(rate):
    scale = min(1., (rate/48000)**2, 96000/rate)
    return tuple(2*round(v*scale) for v in (16, 24, 31))


def _edge(pcm, start, stop, rate, order):
    # Index of the first rising sample. The matched slope impulse in
    # order-n differences has length n-1 and the leading delay is n.
    samples = pcm[start-order:stop+order-2].astype(float)
    delta = np.diff(samples, n=order, axis=0)
    slope = np.column_stack([np.correlate(d, _kernel(order), "valid") for d in delta.T])
    v, q = np.linalg.eigh(slope.T@slope/len(slope))
    weights = q/np.sqrt(np.maximum(v, max(1.e-14, v[-1]*3.e-5)))
    power = np.linalg.norm(slope@weights, axis=1)
    peaks = find_peaks(power, distance=max(1, round(.00016*rate)))[0]
    if len(peaks) < 3:
        return
    top = peaks[np.argsort(-power[peaks])[:3]]
    i = top[0]
    if power[i] < 10 or np.linalg.norm(slope[i]) < 1.e-6:
        return
    return dict(order=order, frame=int(i+start), strength=float(power[i]),
                rivals=[[int(j+start), float(power[j])] for j in top[1:]],
                axis=(slope[i]/np.linalg.norm(slope[i])).tolist())


def _body(pcm, centre, rate, axis):
    """Require a rising, concentrated, audible tone on the measured axis."""
    n = round(.021*rate)
    raw = pcm[centre:centre+n].astype(float)
    first = raw[:round(.011*rate)]
    v, basis = np.linalg.eigh(first.T@first/len(first))
    purity = float(v[-1]/max(1.e-12, v.sum()))
    cosine = float(abs(axis@basis[:, -1]))
    if purity < .75 or cosine < .9:
        return
    earlier = [pcm[centre-round(lo*rate):centre-round(hi*rate)]@axis
               for lo, hi in ((.025, .008), (.0075, .00033))]
    signal = raw@axis
    ceiling = max(float(np.mean(x*x)) for x in earlier)
    power = max(float(np.mean(signal[:round(d*rate)]**2)) for d in (.005, .011))
    if power < 1.e-8 or power < 1.5**2*ceiling:
        return
    spectrum = abs(fft.rfft((signal-signal.mean())*np.hanning(n),
                            n=round(rate*.10), workers=1))**2
    peak = int(spectrum.argmax())
    share = float(spectrum[max(0, peak-8):peak+9].sum()/max(1.e-12, spectrum.sum()))
    if share < .45 or not 40 <= peak*10 <= rate*.4:
        return
    return dict(hz=peak*10, concentration=share, cosine=cosine, purity=purity,
                power=power, preceding_power=ceiling)


def _confirm(pcm, at, rate, frequency):
    step = round(.0005*rate)
    views = []
    for dx in (0, -step, step):
        time = difference_fit(pcm, at+dx, rate, frequency)
        if time is None or time["residual"] > .15:
            return
        spectrum = stereo_fit(pcm, at+dx, rate)
        if spectrum is None or spectrum["residual"] > .80:
            return
        views.append(dict(shift=dx, temporal=time, spectral=spectrum))
    return views


def _resolve(edges, views, rate):
    """Locate the onset without consulting the prior or a nominal drum time."""
    fits = [view[k] for view in views for k in ("temporal", "spectral")]
    starts = [v["frame"] for v in fits]
    corners = [v["frame"] for v in edges]
    joint = corners+starts
    if (max(joint)-min(joint))*4000 <= rate:
        return corners[1], "leading", joint
    ends = [v["frame"]+v["rise_ms"]*rate/1000 for v in fits]
    if (max(starts) >= min(corners) or (max(starts)-min(starts))*8000 > rate or
            (max(ends+corners)-min(ends+corners))*8000 > rate):
        return
    return sorted(starts)[2], "trailing", starts


def corner_contact(source, guide, width, prior, rate, *, check_polarity=False):
    """Measure a tonal contact for listening. No adjustment of approved marks."""
    radius = min(width//2, round(.085*rate))
    start, stop = int(guide-radius+1), int(guide+radius)
    if rate < 32000 or rate > 96000 or start < 64 or stop+64 >= len(source):
        return
    edges = []
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            for order in _orders(rate):
                edge = _edge(source, start, stop, rate, order)
                if edge is None:
                    return
                edges.append(edge)
            at = edges[1]["frame"]
            if (at < round(.057*rate) or at+round(.022*rate) > len(source) or
                    (prior is not None and abs(at-prior)*4000 <= rate) or
                    max(abs(e["frame"]-at) for e in edges)*20000 > rate):
                return
            body = _body(source, at, rate, np.asarray(edges[1]["axis"]))
            if body is None:
                return
            views = _confirm(source, at, rate, body["hz"])
            result = _resolve(edges, views, rate) if views else None
            if result is None:
                if not check_polarity:
                    return
                agreement = predicted_corner(source, at, prior, np.asarray(edges[1]["axis"]),
                                             body["hz"], rate)
                if agreement:
                    return dict(method="predicted_corner", frame=at, side="rising",
                                trials=[v["frame"] for v in edges], body=body, edges=edges,
                                views=views, prediction=agreement, advisory_only=True)
                return
            frame, side, trials = result
            if (not all(start <= v < stop for v in trials) or
                    (prior is not None and abs(frame-prior)*4000 <= rate)):
                return
            return dict(method="tonal_corner", frame=frame, side=side, trials=trials,
                        body=body, edges=edges, views=views, advisory_only=True)
    except (np.linalg.LinAlgError, FloatingPointError):
        return
