"""Distinguish performed timing, the intended warp and the actual deck.

Integer interpolation anchors define an exact fractional output frame.
Judge limits there, before rounding to human-readable microseconds. The
absolute offset from the grid and the original audibility gates still apply.
"""
from __future__ import annotations

from bisect import bisect_right
from fractions import Fraction
from numbers import Integral


def _integer(value):
    if not isinstance(value, Integral) or isinstance(value, bool):
        raise ValueError("Expected integer PCM frames")
    return int(value)


def exact_projection(cells, target_frames, anchors):
    """Signed mapped phase per two-signal witness, relative to the output grid."""
    src, dst = ([_integer(t) for t in clock] for clock in anchors)
    if (len(src) < 2 or len(src) != len(dst)
            or any(t[0] < 0 or any(b <= a for a, b in zip(t, t[1:])) for t in (src, dst))):
        raise ValueError("Invalid source-to-deck anchors")
    phases = []
    for row, tick in zip(cells, target_frames, strict=True):
        target = _integer(tick)
        _, frame, reason, dual, _ = row
        if not dual or frame is None or reason == "outside_clip":
            phases.append(None)
            continue
        t = _integer(frame)
        if not src[0] <= t < src[-1]:
            raise ValueError("Mapped percussion event outside deck")
        i = bisect_right(src, t)-1
        length = src[i+1]-src[i]
        value = (dst[i]-target)*length + (t-src[i])*(dst[i+1]-dst[i])
        phase = Fraction(value, length)
        phases.append([phase.numerator, phase.denominator])
    return phases


def _fraction(p):
    n, d = map(_integer, p)
    if d <= 0:
        raise ValueError("Nonpositive sample denominator")
    return Fraction(n, d)


def _records(size, times, rate):
    rate = _integer(rate)
    if not 16000 <= rate <= 192000 or size % 4:
        raise ValueError("Invalid source clock")
    rows = []
    projected, measured, excess, late, exact = [], [], [], [], []

    def us(value):
        return round(float(value*1_000_000/rate), 6)

    for i, (predicted, observed) in sorted(times.items()):
        drift = observed-predicted
        if abs(predicted)*4000 > rate:
            projected.append(i)
        if abs(observed)*4000 > rate:
            measured.append(i)
        if abs(drift)*4000 > rate:
            excess.append(i)
        if abs(drift)*1000 > 3*rate:
            late.append(i)
        if abs(drift) <= Fraction(1, 2):
            exact.append(i)
        rows.append([i, predicted.numerator, predicted.denominator, observed,
                     us(predicted), us(observed), us(drift)])
    return dict(advisory_only=True, combined_wave_checked=False, rate=rate,
                slots=size, comparable=len(rows), projected_over_250us=projected,
                observed_over_250us=measured, residual_over_250us=excess,
                residual_over_3ms=late, within_half_sample=exact,
                unknown=[i for i in range(size) if i not in times],
                columns=["slot", "projected_numerator", "projected_denominator",
                         "observed_samples", "projected_us", "observed_us", "residual_us"],
                rows=rows)


def deck_residuals(section, observations, rate):
    phases = section["exact_phase"]
    targets = section["target_frames"]
    if len(targets) != len(phases):
        raise ValueError("Incomplete source phase map")
    seen, pairs = set(), {}
    for slot, sample, delta, _, dual, *_ in observations:
        i = _integer(slot)
        if (i in seen or not 0 <= i < len(phases)
                or _integer(sample) - _integer(targets[i]) != _integer(delta)):
            raise ValueError("Inconsistent observed attack position")
        seen.add(i)
        if dual and phases[i] is not None:
            pairs[i] = _fraction(phases[i]), int(delta)
    return _records(len(phases), pairs, rate)


def paired_residuals(tail, head, rate):
    """Signed difference B minus A after their clocks have been checked equal."""
    n = _integer(tail["slots"])
    sides = []
    for item in (tail, head):
        if _integer(item["slots"]) != n or _integer(item["rate"]) != rate:
            raise ValueError("Incompatible residual clocks")
        values = {}
        for slot, num, den, observed, *_ in item["rows"]:
            i = _integer(slot)
            if not 0 <= i < n or i in values:
                raise ValueError("Inconsistent paired witness")
            values[i] = _fraction((num, den)), _integer(observed)
        sides.append(values)
    a, b = sides
    return _records(n, {i: (b[i][0]-a[i][0], b[i][1]-a[i][1])
                        for i in b.keys() & a.keys()}, rate)
