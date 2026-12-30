"""Source-only checks for two failure modes hidden by individual delays.

At 8 kHz the lag returned by the band search is in units of 125 us.
Neither a counterfactual sum nor the sign of a lag identifies a bad source.
"""

from __future__ import annotations

from numbers import Integral

import numpy as np


def bass_stress(tail, head):
    """Compare equal-level separation and signed persistence at half level.

    Each dictionary maps a one-based interior index to the three lags
    (isolated, competing at half RMS, competing at equal RMS). None means
    that the match was ambiguous or too weak. An empty or invalid result
    may never be used as evidence of correct timing.
    """
    def checked(side):
        for i, lags in side.items():
            if (not isinstance(i, Integral) or isinstance(i, bool) or not 1 <= i < 256
                    or len(lags) != 3 or any(
                        v is not None and (not isinstance(v, Integral)
                        or isinstance(v, bool) or abs(v) > 277) for v in lags)):
                raise ValueError("Invalid 8 kHz stress measurement")
        return {int(i): tuple(None if t is None else int(t) for t in values)
                for i, values in side.items() if values[0] == 0}

    left, right = checked(tail), checked(head)
    split = []
    repeated = []
    for i in sorted(left.keys() & right.keys()):
        a, b = left[i][2], right[i][2]
        if (a is not None and b is not None and max(abs(a), abs(b)) <= 24
                and abs(a - b) > 24):
            split.append(dict(beat=i, tail_us=a*125, head_us=b*125,
                              head_minus_tail_us=(b-a)*125))
    for role, side in (("tail", left), ("head", right)):
        for i, (_, half, equal) in sorted(side.items()):
            if (half is not None and equal is not None and min(abs(half), abs(equal)) > 24
                    and half*equal > 0):
                repeated.append(dict(beat=i, role=role, half_us=half*125, equal_us=equal*125))
    return dict(advisory_only=True, output_measured=False, band_hz=[35, 180],
                distinct_tail=len(left), distinct_head=len(right),
                paired_split=split, repeated_drift=repeated,
                inspect_beats=sorted({x["beat"] for x in split + repeated}))


def bass_rows(eligible, measures):
    """Extract native and hypothetical delays from the existing band search."""
    measures = tuple(measures)
    if (len(measures) != 3 or eligible.ndim != 1 or eligible.dtype.kind != 'b'
            or any(t.shape != eligible.shape or ok.shape != eligible.shape
                   or t.dtype.kind not in 'iu' or ok.dtype.kind != 'b' for t, ok in measures)):
        raise ValueError("Inconsistent bass measurements")
    return {int(i)+1: [int(t[i]) if ok[i] else None for t, ok in measures]
            for i in np.flatnonzero(eligible)}


def inspection_priority(coverage, competition, low, *, bass_gap=False):
    """Keep earlier priorities intact and send new warnings to a second pass."""
    if len(coverage) != 2 or type(bass_gap) is not bool:
        raise ValueError("Expected two native coverage reports and a bass flag")
    first = []
    for role, view in zip(("tail", "head"), coverage, strict=True):
        if view["priority"] in ("check", "first"):
            first.append(role + "_coverage")
        if competition[role]["signal"] in ("mask", "lag"):
            first.append(role + "_" + competition[role]["signal"])
    if bass_gap:
        first.append("bass_gap")
    second = []
    if low["paired_split"]:
        second.append("paired_bass_split")
    if low["repeated_drift"]:
        second.append("repeated_bass_drift")
    return dict(advisory_only=True, output_measured=False, all_checks_required=True,
                queue="first" if first else "second" if second else "ordinary",
                primary_reasons=first, additional_reasons=second, bass_stress=low)
