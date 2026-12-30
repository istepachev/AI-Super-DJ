"""Cross-check isolated pitched transients against the stereo background."""
from __future__ import annotations

from numbers import Integral

import numpy as np

from . import attack_tonal, onset_profile


# Vary memory, length of the background excerpt and length of the body.
# All of them must identify the same absolute attack without a timing seed.
_VIEWS = ((1, .025, .014), (2, .036, .012), (4, .041, .013), (6, .032, .011))


def _repeated(x, guide, half, frame, hz, rate):
    """Catch a second strike in the same band suppressed by the first search.

    Demodulate both channels across the cell at the fitted frequency.
    A new, comparable burst must have its own edge, not just a long tail.
    """
    step = max(1, round(.00075*rate))
    marks = np.arange(guide-half, guide+half+1, step)
    length = max(round(.006*rate), round(2.5*rate/hz))
    i = np.arange(length)
    window = np.hanning(length)*np.exp(2.j*np.pi*hz/rate*i)
    starts = np.r_[marks-length, marks, frame+round(.001*rate)]
    trace = np.einsum("ntc,t->nc", x[starts[:, None]+i], window)
    energy = np.sum(abs(trace)**2, axis=1)
    old, new = np.split(energy[:-1], 2)
    candidates = np.flatnonzero((abs(marks-frame) > max(.009*rate, length))
                                & (new > .3*energy[-1]) & (new > 3.*old))
    if not candidates.size:
        return False
    # Short broadband impulses can excite a single demodulation bin.
    # Require the same partial in a second window of double length.
    i = np.arange(2*length)
    window = np.hanning(2*length)*np.exp(2.j*np.pi*hz/rate*i)
    starts = np.r_[marks[candidates], frame]
    trace = np.einsum("ntc,t->nc", x[starts[:, None]+i], window)
    power = np.sum(abs(trace)**2, axis=1)
    return bool(np.any(power[:-1] > .25*power[-1]))


def _locate(x, guide, half, prior, rate):
    peaks = attack_tonal._peaks(x, guide, half, rate)
    if not peaks:
        return
    first = peaks[0]
    if (first["score"] < 3. or first["share"] < .30
            or not 285 < first["centre"] < .39*rate
            or len(peaks) > 1 and peaks[1]["score"]*1.35 > first["score"]):
        return
    results = []
    times = []
    for order, pre, body in _VIEWS:
        z = onset_profile.fit(x, first["start"], first["centre"], rate, order=order,
                              pre=pre, body=body, prior=prior)
        if (not z or not .005 < z["decay"] < .24 or abs(z["hz"]-first["centre"]) > 55
                or z["fit"] < .10 or z["quality"] < .12 or z["coherence"] < .93):
            return
        if any(abs(t-guide) > half or prior is not None and abs(prior-t)*4000 <= rate
               for t in (z["frame"], z["initial"])):
            return
        times.append(z["frame"])
        if (max(times)-min(times))*8000 > rate:
            return
        results.append(z)
    frequencies = [r["hz"] for r in results]
    trials = times+[r["initial"] for r in results]
    if max(frequencies)-min(frequencies) > 12 or (max(trials)-min(trials))*4000 > rate:
        return
    # Excess energy of the best timing outside tolerance in units of
    # pre-attack innovation power. Weak or competing contacts stay open.
    support = [r["sharp"] for r in results]
    if min(support) < .5 or max(support) < 4. or np.median(support) < 2.:
        return
    frame = sorted(times)[1]
    if _repeated(x, guide, half, frame, np.median(frequencies), rate):
        return
    return dict(method="harmonic", frame=frame, trials=trials,
                views=results, peak=first, advisory_only=True)


def harmonic_contact(x, guide, width, prior, rate):
    """Offer a source-only contact, never a drum label or playback anchor."""
    if (not isinstance(x, np.ndarray) or x.ndim != 2 or x.shape[1] != 2
            or x.dtype.kind != "f" or any(not isinstance(t, Integral) or isinstance(t, bool)
                                         for t in (guide, width, prior, rate) if t is not None)
            or guide is None or width is None or rate is None):
        return
    guide, width, rate = int(guide), int(width), int(rate)
    prior = None if prior is None else int(prior)
    if (not 32000 <= rate <= 96000 or not .04*rate <= width <= .5*rate
            or prior is not None and 2*abs(prior-guide) >= width):
        return
    half = (width-1)//2
    radius = half+round(.05*rate)
    if guide-radius < 0 or guide+radius >= len(x):
        return
    block = x[guide-radius:guide+radius+1]
    if not np.isfinite(block).all() or np.max(abs(block)) >= 1.:
        return
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            return _locate(x, guide, half, prior, rate)
    except (np.linalg.LinAlgError, FloatingPointError):
        return
