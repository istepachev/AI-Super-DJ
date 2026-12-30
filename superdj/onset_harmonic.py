"""Cross-check isolated pitched transients against the stereo background."""
from __future__ import annotations

import numpy as np

from . import attack_tonal, onset_profile


# Vary memory, length of the background excerpt and length of the body.
# All of them must identify the same absolute attack without a timing seed.
_VIEWS = ((1, .025, .014), (2, .036, .012), (4, .041, .013), (6, .032, .011))

# A distinct fit for strongly coloured backgrounds. Change the predictor
# order and move its training boundary as well as both ends of the body.
# Longer predictors can sharpen an incorrect edge. Require near sample
# identity and stable ramp length across all views in this route.
_LONG = ((7, .022, .015, .0016), (11, .033, .011, .0007),
         (16, .026, .014, -.001), (24, .042, .012, 0.))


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


def _locate(x, guide, half, prior, rate, *, extended=False):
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
    views = _LONG if extended else [(*v, 0.) for v in _VIEWS]
    for order, pre, body, offset in views:
        pivot = first["start"]+round(offset*rate)
        z = onset_profile.fit(x, pivot, first["centre"], rate, order=order,
                              pre=pre, body=body, prior=prior)
        if (not z or not .005 < z["decay"] < .24 or abs(z["hz"]-first["centre"]) > 55
                or z["fit"] < .10 or z["quality"] < .12 or z["coherence"] < .93):
            return
        if extended and z["sharp"] < 4.:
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
    if extended:
        lengths = [z["rise"] for z in results]
        if max(trials)-min(trials) > 1 or (max(lengths)-min(lengths))*8000 > rate:
            return
    frame = sorted(times)[1]
    if _repeated(x, guide, half, frame, np.median(frequencies), rate):
        return
    return dict(method="resonance" if extended else "harmonic", frame=frame, trials=trials,
                views=results, peak=first, advisory_only=True)


def _contact(x, guide, width, prior, rate, *, extended):
    """Offer a source-only contact, never a drum label or playback anchor."""
    cell = onset_profile.checked_cell(x, guide, width, prior, rate)
    if cell is None:
        return
    guide, half, prior, rate = cell
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            return _locate(x, guide, half, prior, rate, extended=extended)
    except (np.linalg.LinAlgError, FloatingPointError):
        return


def harmonic_contact(x, guide, width, prior, rate):
    return _contact(x, guide, width, prior, rate, extended=False)


def resonance_contact(x, guide, width, prior, rate):
    """Offer a contact from four longer predictors only as a last resort."""
    return _contact(x, guide, width, prior, rate, extended=True)
