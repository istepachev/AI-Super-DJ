"""Verify the 'and' of each beat independently of its two quarter-note anchors."""
from __future__ import annotations

import numpy as np

from .source_deck_fronts import _bright, _change, _transport


def _native_middle(observations, i, period, rate):
    """Project nearby *measured* native attacks. Alternate accents can differ."""
    votes = []
    for row in observations[max(0, i-8):i+9]:
        s = row.get("source_front")
        if (s is None or row.get("offset") is None or "competing_offset" in row
                or row["method"] in ("primary", "unobserved", "insufficient_context")):
            continue
        x = row["index"] - i - .5
        votes.append((x, s - x * period))
    # First try all neighbouring beats. With alternating kicks and claps,
    # use a stable phase of the same metrical position as the left beat.
    for group in (votes, [v for v in votes if int(v[0]+.5) % 2 == 0]):
        if len(group) < 4:
            continue
        x, y = np.array(group).T
        support = abs(y-np.median(y)) <= .00048*rate
        if (support.sum() < max(4, .70*len(group))
                or not np.any(x[support] < 0) or not np.any(x[support] > 0)):
            continue
        slope, origin = np.polyfit(x[support], y[support], 1)
        if abs(slope) <= .00009*rate:
            return int(round(origin)), int(support.sum())
    return None


def _leading(change, rate):
    """Keep the first onset when a louder layer follows a few ms later."""
    event = _bright(change, rate)
    centre = len(change)//2
    if event and event[0]-centre > .004*rate:
        # Exclude the stronger layer from the energy comparison. Never
        # create an edge by cutting the waveform before differentiation.
        early = change.copy()
        early[centre+round(.0035*rate):] = 0
        first = _bright(early, rate)
        if first and abs(first[0]-centre) < .001*rate:
            return first[0]
    return event[0] if event else None


def measure_eighths(source, deck, quarters, controls, native_bpm, rate):
    """One row per interval. Controls are local deck frames at 0, 1/4, 1/2, ...

    Only a straight, independently observable source onset and unique transfer
    can become a correction. Uncertain timing or native swing stays untouched.
    """
    frames = np.asarray(controls)
    if (rate < 16000 or not np.isfinite(native_bpm) or native_bpm <= 0
            or any(a.ndim != 2 or a.shape[1] != 2 for a in (source, deck))
            or not len(quarters) or frames.shape != (4*len(quarters)+1,)
            or frames.dtype.kind not in "iu" or frames[0] < 0 or frames[-1] > len(deck)
            or np.any(frames[1:] <= frames[:-1])
            or any(r["index"] != i or r["target"] != frames[4*i]
                   for i, r in enumerate(quarters))):
        raise ValueError("Invalid source, deck or phase controls")
    radius = round(.035*rate)
    rows = []
    for i, target in enumerate(frames[2::4]):
        target = int(target)
        row = dict(index=i, target=target, offset=None, method="unknown_phase")
        rows.append(row)
        fit = _native_middle(quarters, i, rate*60/native_bpm, rate)
        if fit is None:
            continue
        centre, support = fit
        row.update(source_mid=centre, support=support, method="insufficient_context")
        if min(centre, len(source)-centre, target, len(deck)-target) < radius:
            continue
        src = _change(source[centre-radius:centre+radius])
        dst = _change(deck[target-radius:target+radius])
        if not np.isfinite(src).all() or not np.isfinite(dst).all():
            raise ValueError("Non-finite PCM in subdivision window")
        onset = _leading(src, rate)
        row.update(method="unobserved")
        if onset is None:
            continue
        row.update(source_front=centre+onset-radius, native_offset=onset-radius)
        if abs(onset-radius) > .00035*rate:
            row.update(method="native_displacement")
            continue
        row.update(method="unconfirmed_transfer")
        match = _transport(src, dst, onset, rate)
        if not match:
            continue
        lag, score = match
        row.update(matched_offset=lag, correlation=round(score, 6))
        # Remeasure the actual output change point. The correlation maximum
        # alone may be several samples away after a speed change.
        location = target + lag
        if not radius <= location <= len(deck)-radius:
            continue
        observed = _leading(_change(deck[location-radius:location+radius]), rate)
        if observed is None or abs(observed-radius) > round(.00023*rate):
            continue
        offset = lag + observed - radius
        if abs(offset) <= .010*rate:
            row.update(method="straight_eighth", offset=offset)
    return rows


def paired_eighths(a, b):
    """Return edit tables only for shared attacks. Keep original evidence intact."""
    if not a or len(a) != len(b):
        raise ValueError("Expected two complete subdivision tables")
    left, right = [], []
    for i, (x, y) in enumerate(zip(a, b)):
        if (x["index"] != i or y["index"] != i
                or x["target"]-a[0]["target"] != y["target"]-b[0]["target"]):
            raise ValueError("Mismatched subdivision clocks")
        confirmed = all(t["method"] == "straight_eighth" and t["offset"] is not None
                        for t in (x, y))
        for rows, t in ((left, x), (right, y)):
            rows.append(t.copy() if confirmed else dict(t, offset=None, method="unpaired"))
    return left, right


def align_eighths(deck, rows, controls, rate, lock_samples):
    """Isolate each correction between the adjacent sixteenths, with guards."""
    frames = np.asarray(controls)
    if (frames.shape != (4*len(rows)+1,) or frames.dtype.kind not in "iu"
            or frames[0] < 0 or frames[-1] > len(deck) or not rows
            or np.any(frames[1:] <= frames[:-1]) or rate < 16000
            or deck.ndim != 2 or deck.shape[1] != 2 or not np.isfinite(deck).all()):
        raise ValueError("Invalid deck or phase controls")
    result = deck.copy()
    edits = []
    for i, row in enumerate(rows):
        left, k, right = map(int, frames[4*i+1:4*i+4])
        off = row["offset"]
        if (row["index"] != i or row["target"] != k
                or off is not None and (type(off) is not int or abs(off) > .010*rate
                                         or row["method"] != "straight_eighth")):
            raise ValueError("Invalid eighth-note observation")
        if not off:
            continue
        extent = min(k-left, right-k) - round(.015*rate)
        if extent < round(.060*rate):
            raise ValueError("Insufficient room to protect adjacent attacks")
        lo, hi = k-extent, k+extent
        pcm, joins = lock_samples(deck[lo:hi].copy(), rate, [(extent+off, extent)],
                                  maximum_shift_seconds=.010)
        guard = round(.010*rate)
        if (pcm.shape != deck[lo:hi].shape or not np.isfinite(pcm).all()
                or np.max(np.abs(pcm)) >= 1
                or not np.array_equal(pcm[extent-guard:extent+guard], deck[k+off-guard:k+off+guard])
                or not np.array_equal(pcm[:guard], deck[lo:lo+guard])
                or not np.array_equal(pcm[-guard:], deck[hi-guard:hi])):
            raise ValueError("Eighth-note transport damaged protected PCM")
        result[lo:hi] = pcm
        edits.append(dict(index=i, start=lo, end=hi, joins_relative_to_start=joins))
    return result, edits
