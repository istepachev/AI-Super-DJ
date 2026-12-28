"""Cross-check attacks after changing only the proposed phase of the search.

The same samples, separated layer and clip boundaries must be used each
time. Search probes are not new votes in context_consensus. A probe can
never add, move or remove an attack in the original timeline.
"""
from numbers import Integral

import numpy as np


def _frame(row, index, tick, length, stride):
    def integer(v):
        if isinstance(v, bool) or not isinstance(v, Integral):
            raise ValueError("Expected a sample number")
        return int(v)

    if integer(row["slot"]) != index or integer(row["guide"]) != tick:
        raise ValueError("Incorrect guide in phase probe")
    frame = row.get("frame")
    event = row.get("event")
    if event is None:
        if frame is not None:
            raise ValueError("Missing observation for reported frame")
        return None
    frame = integer(frame)
    if (not 0 <= frame < length or frame-tick != integer(event["offset"])
            or 2*abs(frame-tick) >= stride):
        raise ValueError("Invalid source frame in phase probe")
    return None if row.get("clipped") else frame


def phase_probe(source, drums, ticks, rate, original, *, beats_per_bar=4):
    """Remeasure independently on either side of the original clock.

    The 250 us interval is the *total* spread of the three measurements.
    Large displacements and cells near clip edges remain in the report.
    Coordinates in this report are relative to the common input buffer.
    """
    from .review_events import analyze_percussion
    from .review_percussion import _check_inputs

    if (len(source) != len(drums) or not isinstance(beats_per_bar, Integral)
            or beats_per_bar not in (3, 4)):
        raise ValueError("Expected equal timelines and 3 or 4 quarters per bar")
    q = _check_inputs(source, ticks, rate, fast=True)
    _check_inputs(drums, q, rate, fast=True)
    if len(q) != len(original):
        raise ValueError("Different number of subdivisions")
    delta = round(rate*.010375)
    strides = np.diff(q)
    steps = [int(min(strides[max(0, i-1):i+1])) for i in range(len(q))]

    def measured(rows, shift):
        if len(rows) != len(q):
            raise ValueError("Incomplete phase probe")
        return [_frame(row, i, int(q[i])+shift, len(source), steps[i])
                for i, row in enumerate(rows)]

    baseline = measured(original, 0)
    shifts = [-delta, delta]
    if q[0] < delta or q[-1]+delta >= len(source):
        # No shifted audio, padding, clipped guide or one-sided inference.
        return dict(status="insufficient_margin", shift_samples=shifts,
                    observed=sum(v is not None for v in baseline), cells=[])
    from .pulse_candidates import extras
    shifted = [analyze_percussion(source, drums, q+shift, rate, beats_per_bar=beats_per_bar)
               for shift in shifts]
    sides = [measured(rows, shift) for rows, shift in zip(shifted, shifts)]
    cells = []
    for i, (left, middle, right) in enumerate(zip(sides[0], baseline, sides[1])):
        spread = None
        if middle is None:
            status = "unconfirmed" if left is right is None else "probe_only"
        elif 2*(abs(middle-int(q[i]))+delta) >= steps[i]:
            status = "edge_of_cell"
        elif left is None or right is None:
            status = "intermittent"
        else:
            spread = max(left, middle, right)-min(left, middle, right)
            status = "stable" if spread*1000000 <= 250*rate else "disagreement"
        additional = {name: extras(rows[i], i, len(source)) for name, rows in
                      zip(("earlier", "original", "later"), (shifted[0], original, shifted[1]))}
        cells.append(dict(slot=i, original=middle, earlier=left, later=right, additional=additional,
                          span_samples=spread,
                          span_us=None if spread is None else spread*1.e6/rate,
                          status=status))
    def per_cell(label):
        return [sum(v["status"] == label for v in cells[k::4]) for k in range(4)]
    return dict(status="measured", shift_samples=shifts, rate=int(rate),
                observed=sum(v is not None for v in baseline), cells=cells,
                counts={k:per_cell(k) for k in sorted({v["status"] for v in cells})},
                scope="same audio, changed guides only; sensitivity, not accuracy")
