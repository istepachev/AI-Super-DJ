"""Bounds from measured source times, not an error bar on the mixed wave."""
from bisect import bisect_right
from fractions import Fraction


def projected_samples(grid, target, tick, frame):
    """Exact signed sample offset at the mapped frame, excluding pre-roll."""
    k = bisect_right(grid, frame)-1
    if not 0 <= k < len(grid)-1:
        return None
    scale = Fraction(target[k+1]-target[k], grid[k+1]-grid[k])
    return target[k]-tick+(frame-grid[k])*scale


def _bounds(review, role, rate, target, ticks):
    from .pulse_precision import precision_report

    # Recompute from the original observations. A caller-provided summary
    # must not turn a single layer, a clipped edge or a guide into a vote.
    quality = precision_report(review["contexts"], review.get("phase_probe"), rate,
                               beats_per_bar=review["beats_per_bar"])
    out = {}
    if quality["status"] != "measured":
        return quality["status"], out
    grid = [int(v) for v in review["quarter_frames"]]
    for i, row in enumerate(quality["cells"]):
        if row["status"] not in ("same_sample", "within_250us"):
            continue
        if row["frame"] != review["points"][i]["frame"]:
            raise ValueError(f"{role} witness differs from source review")
        # A monotone map need only be evaluated at its endpoints, even
        # when the rate changes inside this small measured interval.
        ends = [projected_samples(grid, target, ticks[i], f)
                for f in row["corroborating_frames"]]
        if None not in ends:
            out[i] = tuple(x*1_000_000/rate for x in ends)
    return quality["status"], out


def _status(limits, threshold):
    lo, hi = limits
    if lo > threshold or hi < -threshold:
        return "outside"
    if lo >= -threshold and hi <= threshold:
        return "inside"
    return "straddles"


def projected_ranges(outgoing, incoming, rate, target, ticks):
    """Conservative range on all corroborated timestamps and both guide shifts."""
    left, a = _bounds(outgoing, "tail", rate, target, ticks)
    right, b = _bounds(incoming, "head", rate, target, ticks)
    gaps = {i: (b[i][0]-a[i][1], b[i][1]-a[i][0]) for i in sorted(a.keys() & b.keys())}
    n = len(ticks)
    def risks(bounds):
        def label(tolerance):
            return {k: [i for i,pair in bounds.items() if _status(pair, tolerance) == k]
                    for k in ("outside", "straddles")}
        return dict(measured=len(bounds), unverified=[i for i in range(n) if i not in bounds],
                    at_250us=label(250), at_3000us=label(3000),
                    signed_intervals_us=[[i, round(float(lo), 3), round(float(hi), 3)]
                                         for i, (lo, hi) in bounds.items()])
    return dict(outgoing_status=left, incoming_status=right, outgoing=risks(a),
                incoming=risks(b), incoming_minus_outgoing=risks(gaps),
                paired_by_division=[sum(i%4==k for i in gaps) for k in range(4)],
                advisory_only=True, combined_wave_checked=False,
                scope="corroborated source positions under piecewise linear timing only")
