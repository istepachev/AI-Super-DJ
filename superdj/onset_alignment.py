"""Reconcile two timing references before accepting a native attack repair.

The top-end stereo front and the main drum estimate need not mark the same
sample. A native copy preserves their separation, while an elastic clock
can change it. Intersect both tolerances (and the opposing deck's interval,
if it is available). Keep the original clocks, guards and negative results.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np

from . import attack_preservation as native
from . import onset_route as route


def offsets(rate, source_offset, intended, *, other_errors=()):
    """All integer translations satisfying the complete set of inequalities.

    Each error supplied by the opposite deck refers to its own intended
    phase. Include both endpoints of any measurement interval.
    """
    rate, offset = route._integer(rate), route._integer(source_offset)
    if not 32000 <= rate <= 192000 or not isinstance(intended, Fraction):
        raise ValueError("An exact phase and a supported rate are required")
    if len(other_errors) not in (0, 2) or (other_errors and (
            not all(isinstance(v, Fraction) for v in other_errors)
            or other_errors[0] > other_errors[1])):
        raise ValueError("Invalid opposing interval")
    bias = intended-offset
    # Bright offset is measured in the original stereo clock. Zero
    # translation leaves it intact. The drum has its own rational target.
    goals = (Fraction(0), bias, *(bias+v for v in other_errors))
    radius = Fraction(rate, 4000)
    lo, hi = max(goals)-radius, min(goals)+radius
    if lo > hi:
        return []
    def cost(d):
        errors = [abs(d-v) for v in goals]
        return max(errors), sum(errors), abs(d), d
    return sorted(range(-((-lo)//1), hi//1+1), key=cost)


def _identity(before, after, phase, actual):
    return (after.get("source_front") == before["source_front"]
            and after["method"] == before["method"]
            and after.get("support") == before.get("support")
            and after["offset"] == phase+actual
            and after.get("matched_offset") == phase+actual
            and after.get("correlation", 0) >= before["correlation"])


def _attempt(source, deck, src, dst, rate, i, marks, hit, reserved, delta):
    # Express the *same absolute* observed sample in the local copy
    # window. The public input and output anchors never move.
    local = list(dst)
    local[i] += delta
    if (not 0 <= local[i] < len(deck)
            or any(b-a < .060*rate for a, b in zip(local, local[1:]))):
        return None, "unsafe_spacing"
    relative = dict(hit, offset=hit["offset"]-delta,
                    matched_offset=hit["matched_offset"]-delta)
    return native._proposal(source, deck, src, local, rate, i, marks, relative, reserve=reserved)


def _same_samples(x, y, start, stop):
    return 0 <= start < stop <= min(len(x), len(y)) and np.array_equal(
        x[start:stop], y[start:stop])


def _review(source, deck, preview, src, dst, rate, i, marks, observations,
            before, row, phase, delta, proposal, contacts):
    left, audio, patch, _ = proposal
    start, stop = left, left+len(audio)
    # This operation can only replace an identified native copy, never
    # overwrite an unrelated adjustment in an adjacent cell.
    a, b = before[0], before[0]+len(before[1])
    if not np.array_equal(preview[a:b], before[1]):
        return None, "different_preview"
    for lo, hi in ((start, a), (b, stop)):
        if lo < hi and not _same_samples(preview, deck, lo, hi):
            return None, "occupied"
    output = preview.copy()
    output[a:b] = deck[a:b]
    output[start:stop] = audio
    radius = round(rate*.033)
    for at in (0, len(deck), *contacts):
        if not _same_samples(output, preview, max(0, at-radius), min(len(deck), at+radius)):
            return None, "protected_samples"
    for k, at in enumerate(dst):
        if k != i and not _same_samples(output, preview, max(0, at-radius), min(len(deck), at+radius)):
            return None, "neighbour_samples"
    check = native.measure_deck_fronts(source, output, src, dst, rate)
    for k, item in enumerate(check):
        if k != i and observations[k] != item:
            return None, "changed_neighbour"
    old = observations[i]
    if (not _identity(old, check[i], phase, delta)
            or native._identity(source, output, src[i], dst[i], phase, check[i], rate, marks) is None):
        return None, "bright_front"
    p, q, frames = patch["source_start"], patch["deck_start"], patch["frames"]
    if (q-p != dst[i]+delta-src[i]
            or not np.array_equal(source[p:p+frames], output[q:q+frames])):
        return None, "different_samples"
    power = lambda clip: float(np.mean(clip.astype(float)**2))
    db = float(10*np.log10(max(1.e-30, power(output))/max(1.e-30, power(deck))))
    if abs(db) > .10:
        return None, "deck_gain"
    verified = route.isolated(source, output, row["source"], row["target"], rate)
    span = verified["stable_range"]
    expected = row["source"]-src[i]+dst[i]+delta-row["target"]
    # Re-acquire the identical PCM, not simply a nearby major peak.
    if not span or span != [expected, expected]:
        return None, "drum_front"
    errors = route.residual(row, span)
    if max(map(abs, errors))*4000 > rate:
        return None, "drum_timing"
    return (output, dict(copy=patch, db=db, isolated=span,
                         errors=[[v.numerator, v.denominator] for v in errors])), None


def preview_alignment(source, deck, preview, cells, source_frames, output_frames, rate, *,
                      slot, groups, protected, other_errors=(), contacts=()):
    """Evaluate one proposed copy. Return the prior preview verbatim on refusal.

    Slot, groups and protected use the full subdivision numbering. Supply
    every anchor, direct lock, competing contact and manual edit as protected.
    Other protected output sample locations go in contacts. Multiple
    contacts cannot be passed as a single drum. An unsuccessful
    result neither clears the previous edit nor authorizes a fallback.
    """
    rows = route.clock(cells, source_frames, output_frames)
    slot = route._integer(slot)
    rate = route._integer(rate)
    contacts = tuple(map(route._integer, contacts))
    if (not 32000 <= rate <= 192000 or not 0 < slot < len(rows)
            or len(deck) != output_frames[-1] or source_frames[0] < 0
            or source_frames[-1] > len(source) or slot not in groups
            or any(t < 0 or t >= len(deck) for t in contacts)
            or any(b-a < .060*rate for grid in (source_frames, output_frames)
                   for a, b in zip(grid, grid[1:]))):
        raise ValueError("Invalid full clock, slot or group")
    if (not preview.size or preview.shape != deck.shape or preview.dtype != deck.dtype
            or not np.isfinite(preview).all() or np.max(np.abs(preview)) >= 1.
            or np.shares_memory(preview, source) or np.shares_memory(preview, deck)):
        raise ValueError("Expected distinct finite stereo samples for the preview")
    src, dst, rate, group, avoid = native._inputs(
        source, deck, source_frames[1:-1], output_frames[1:-1], rate,
        {route._integer(k)-1: v for k, v in groups.items()},
        [route._integer(k)-1 for k in protected if route._integer(k) != 0])
    i, row = slot-1, rows[slot]
    base = dict(slot=slot, cleared=False, candidate_only=True, attempts=[])
    def refusal(reason):
        return preview.copy(), dict(base, status="refused", reason=reason)
    if i in avoid:
        return refusal("protected")
    if (row["status"] != "measured" or row["role"] != "drums"
            or group[i] != (row["source"]-src[i],)):
        return refusal("different_contact")
    intended = Fraction(*row["phase"])
    marks = group[i]
    options = offsets(rate, marks[0], intended, other_errors=other_errors)
    if not options:
        return refusal("incompatible")
    if 0 in options:
        return refusal("already_feasible")
    original = native.measure_deck_fronts(source, deck, src, dst, rate)
    hit = original[i]
    if any(hit.get(name) is None for name in ("offset", "source_front", "matched_offset")):
        return refusal("unmeasured")
    phase = int(hit["source_front"]-src[i])
    reserved = set(group) | avoid
    before, reason = native._proposal(source, deck, src, dst, rate, i, marks, hit, reserve=reserved)
    if reason:
        return refusal(reason)
    seen = native.measure_deck_fronts(source, preview, src, dst, rate)
    if not _identity(hit, seen[i], phase, 0):
        return refusal("different_preview")
    measured = route.isolated(source, deck, row["source"], row["target"], rate)
    if measured["stable_range"] is None:
        return refusal("unknown_drum")
    base.update(phase=phase, source_contact=marks[0], intended=row["phase"],
                observed=measured["stable_range"], choices=options,
                opposing=[[t.numerator, t.denominator] for t in other_errors])
    for delta in options:
        prop, reason = _attempt(source, deck, src, dst, rate, i, marks, hit, reserved, delta)
        if prop is not None:
            result, reason = _review(source, deck, preview, src, dst, rate, i, marks, seen,
                                     before, row, phase, delta, prop, contacts)
            if result is not None:
                return result[0], dict(base, status="preview", delta=delta,
                                       bright=phase+delta, **result[1])
        base["attempts"].append([delta, reason])
    return refusal("no_safe_copy")
