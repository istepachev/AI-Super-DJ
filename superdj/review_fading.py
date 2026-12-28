"""Recover a faint, audible third stroke of a decaying percussion repeat.

Search the original stereo and the corresponding drum estimate independently.
Two earlier, stronger events must predict a unique waveform in both signals.
The clock limits the search. Only a measured leading edge can supply a frame.
"""
from copy import deepcopy

import numpy as np
from scipy.signal import sosfiltfilt

from .review_witness import _sos, support
from .source_deck_fronts import _match


def _window(x, centre, half):
    if centre < half or centre + half > len(x):
        return None
    return x[centre-half:centre+half].astype(np.float64, copy=False)


def _energy(x):
    return float(10*np.log10(1.e-14+np.mean(x*x)))


def _find_copy(original, candidate, rate, radius):
    """Two non-overlapping pass bands, independent searches in each."""
    ms = rate/1000
    width = round(16*ms)
    mid = len(original)//2
    evidence = []
    for low, high in ((500, 1500), (1800, 3200)):
        filt = _sos(rate, low, high)
        a = sosfiltfilt(filt, original, axis=0)[mid:mid+width]
        b = sosfiltfilt(filt, candidate, axis=0)[mid-radius:mid+radius+width]
        at, score, other = _match(b, a, round(1.25*ms))
        if (at in (0, 2*radius) or score < .80 or score-other < .10
                or _energy(a) < -58):
            return None
        loss = _energy(a)-_energy(b[at:at+width])
        if not 3 < loss < 48:
            return None
        evidence.append(dict(band=low, offset=at-radius, corr=score,
                             gap=score-other, loss_db=loss))
    return evidence


def _leading_edge(window, rate, centre):
    """Identify fresh short energy, excluding continuous tones and tails."""
    ms = rate/1000
    y = sosfiltfilt(_sos(rate, 450, 3200), window, axis=0)
    c = len(y)//2 + centre
    before = _energy(y[c-round(12*ms):c-round(4*ms)])
    head = _energy(y[c:c+round(10*ms)])
    after = _energy(y[c+round(23*ms):c+round(36*ms)])
    if head < -60 or head-before < 8 or head-after < 5:
        return None
    left, right = c-round(3*ms), c+round(6*ms)
    step = round(ms)
    powers = np.r_[0., np.cumsum(np.mean(y[left:right+step]**2, axis=1))]
    envelope = (powers[step:]-powers[:-step])/step
    # Use the same fraction of the rise above the bed in each recording.
    # A fixed level marks later cycles of the very soft copies.
    floor = 10**(before/10)
    threshold = floor + .10*(float(envelope.max())-floor)
    above = np.flatnonzero(envelope >= threshold)
    if not len(above) or not above[0]:
        return None
    first = int(above[0])
    if np.count_nonzero(envelope[first:first+step] >= threshold) < .6*step:
        return None
    return dict(offset=left+first+step//2-len(y)//2, rise_db=head-before,
                decay_db=head-after, head_db=head)


def _repeat(inputs, pair, guide, rate, reach):
    half = round(.108*rate)
    windows = [_window(x, guide-start, half) for x, start in inputs]
    if any(w is None for w in windows):
        return None
    proof = []
    for peer in pair:
        bands = []
        for (x, start), target in zip(inputs, windows):
            template = _window(x, peer['frame']-start, half)
            if template is None:
                return None
            found = _find_copy(template, target, rate, reach)
            if not found:
                return None
            bands.append(found)
        shifts = [b['offset'] for group in bands for b in group]
        if max(shifts)-min(shifts) > round(.15e-3*rate):
            return None
        proof.append(dict(peer=peer['slot'], offset=round(np.median(shifts)), bands=bands))
    # Earlier reference points may have been placed at different thresholds.
    # Only accept two distinct references with agreeing timing and decreasing power.
    if abs(proof[0]['offset']-proof[1]['offset']) > round(.003*rate):
        return None
    if any(a['loss_db']-b['loss_db'] < 3
           for first, second in zip(proof[0]['bands'], proof[1]['bands'])
           for a, b in zip(first, second)):
        return None
    centre = round(np.mean([entry["offset"] for entry in proof]))
    leading = [_leading_edge(w, rate, centre) for w in windows]
    if any(e is None for e in leading):
        return None
    offset = leading[0]["offset"]
    if (abs(offset-leading[1]["offset"]) > round(.50e-3*rate)
            or abs(offset) >= reach):
        return None
    mid = half+offset
    pad = round(.05*rate)
    matches = support(*(w[mid-pad:mid+pad] for w in windows), rate)
    if len(matches) < 2:
        return None
    return dict(method="fading_repeat", offset=offset, proof=proof,
                leading=leading, matches=matches)


def recover_fading_repeats(source, drums, events, rate, *, drum_start=0, fast=False):
    """Recover only repeated percussion, never revising accepted events."""
    if (not isinstance(rate, (int, np.integer)) or not 16000 <= rate <= 192000
            or not isinstance(drum_start, (int, np.integer)) or drum_start < 0
            or drum_start+len(drums) > len(source)
            or any(x.ndim != 2 or x.shape[1] != 2 or x.dtype.kind != "f"
                   or not np.isfinite(x).all() for x in (source, drums))):
        raise ValueError("Invalid source or drum estimate")
    q = np.array([e["guide"] for e in events])
    if (len(q) < 4 or len(q)%4 or q.dtype.kind not in "iu"
            or q[0] < drum_start or q[-1] >= drum_start+len(drums)
            or np.any(np.diff(q.astype(np.int64)) < (.06 if fast else .09)*rate)
            or any(r["slot"] != i for i, r in enumerate(events))):
        raise ValueError("Invalid event clock")
    result = deepcopy(events)
    inputs = ((source, 0), (drums, drum_start))
    for t, event in enumerate(events):
        if (event.get('event') is not None or event.get('clipped') or
                event.get('locked') or event.get('manual')):
            continue
        guide = int(q[t])
        stride = min(np.diff(q[max(0, t-1):t+2]))
        reach = min(round(.42*stride), round(.052*rate))
        candidates = []
        for step in (1, 2, 3, 4):
            if t < 2*step:
                break
            pair = [events[t-2*step], events[t-step]]
            if any(p.get('event') is None or p.get("reason") in
                   ("short_repeat", "fading_repeat", "clipped") for p in pair):
                continue
            if any(abs(p["frame"]-int(p["guide"])) > reach for p in pair):
                continue
            found = _repeat(inputs, pair, guide, rate, reach)
            if found:
                candidates.append(found)
        if candidates and np.ptp([c['offset'] for c in candidates]) <= .0005*rate:
            hit = candidates[0]
            result[t].update(event=hit, frame=guide+hit['offset'], reason=hit['method'])
    return result
