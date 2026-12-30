"""Source and render clocks of legacy native-rate transition excerpts.

The project subdivisions, additional source pulse and actual render
anchors have different meanings. Double-time and ternary clocks remain
independent measurements. Interpolated search centres are never hits.
"""
from __future__ import annotations

from fractions import Fraction

from superdj.attack_displacement import exact_projection
from tools.benchmark_album_history import RATE, _clock, require


def _interpolate(ticks, values, steps):
    """Integer nearest-even interpolation on a shared rational clock."""
    i, out = 0, []
    for t in steps:
        while i+1 < len(ticks)-1 and ticks[i+1] < t:
            i += 1
        left, right = ticks[i:i+2]
        low, high = values[i:i+2]
        require(left <= t <= right, "projection outside transition")
        out.append(round(low+Fraction((t-left)*(high-low), right-left)))
    return out


def clocks(lane, y):
    """Return original master controls and extra 1/4-source-beat searches."""
    x = lane["x"]
    _clock(x)
    _clock(y, y[-1])
    n = len(y)-1
    ratio = Fraction(lane["ratio"])
    require(len(x) == n+1 and n % 16 == 0 and ratio in (1, 2, Fraction(1, 2), Fraction(3, 2)),
            "incomplete pulse map")
    base = list(range(0, n*3+1, 3))
    require((lane["extra"] is not None) == (ratio == Fraction(3, 2)), "extra clock")
    if lane["extra"] is not None:
        xx, yy = lane["extra"]
        _clock(xx)
        _clock(yy, y[-1])
        # Each project quarter has 12 units. The triplet pulse adds a
        # control every eight units, including coincident bar boundaries.
        ticks = sorted(set(base) | set(range(0, n*3+1, 8)))
        require(len(ticks) == len(xx) == len(yy) and xx[0] == x[0] and xx[-1] == x[-1]
                and _interpolate(ticks, yy, base) == y, "ternary pulse map")
    else:
        xx, yy, ticks = x, y, base
    project = (_interpolate(ticks, xx, base), y)
    result = {"project": project}
    if ratio != 1:
        step = 3/ratio
        require(step.denominator in (1, 2), "unsupported source clock")
        # Work on twice the resolution to preserve the half step at 2:1.
        twice = [t*2 for t in ticks]
        positions = range(0, n*6+1, int(step*2))
        result["natural"] = (_interpolate(twice, xx, positions), _interpolate(twice, yy, positions))
    for src, dst in result.values():
        _clock(src)
        _clock(dst, y[-1])
        require((len(src)-1) % 4 == 0 and min(b-a for a, b in zip(src, src[1:])) >= RATE*.060,
                "incomplete or narrow clock")
    return (xx, yy), result


def map_deck(anchors, side, native):
    """A native trim uses one fixed origin. It has no internal warp."""
    require(side in ("a", "b") and type(native) is bool, "render side")
    x, y = anchors
    at = 0 if side == "a" else -1
    origin = x[at]-y[at]
    if native:
        require(origin >= 0 and max(abs(i-k-origin) for i, k in zip(x, y, strict=True)) <= 44,
                "native trim drift")
        return [origin, origin+y[-1]], [0, y[-1]]
    return x, y


def project(observations, guides, anchors):
    """Preserve native performance phases including outside-range hits."""
    x, y = guides
    source, output = anchors
    require(len(x) == len(y) == len(observations)+1 and output[-1] == y[-1],
            "event count")
    entries, rows = [], []
    for slot, (tick, obs) in enumerate(zip(x[:-1], observations, strict=True)):
        lag, reason = obs
        require(type(reason) is str and bool(reason), "evidence class")
        require(lag is None or type(lag) is int, "native lag")
        frame = None if lag is None else tick+lag
        status = "unconfirmed" if frame is None else (
            "measured" if source[0] <= frame < source[-1] else "outside_clip")
        rows.append(dict(slot=slot, source=frame, status=status,
                         role="unconfirmed" if frame is None else "drums"))
        entries.append((slot, frame, status, frame is not None, None))
    phases = exact_projection(entries, y[:-1], (source, output))
    for row, grid, phase in zip(rows, y[:-1], phases, strict=True):
        target = None if phase is None else round(grid+Fraction(*phase))
        if target is not None and not 0 <= target < y[-1]:
            row["status"] = "outside_output"
        row.update(phase=phase, grid=grid, target=target)
    return rows
