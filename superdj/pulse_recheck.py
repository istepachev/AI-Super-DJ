"""Measure one disputed stereo onset again without centring on either answer.

Keep two different questions separate. A repeatable source transient can
guide inspection. It cannot certify which instrument sounded, turn a
missing hit into a measured one, or change any playback timing.
"""
import numpy as np

from .pulse_consensus import _integer
from .pulse_spatial import local_fits, source_fronts


def probe_radius(rate):
    rate = _integer(rate)
    if not 16000 <= rate <= 192000:
        raise ValueError("Invalid native rate")
    return round(.3*rate)+round(.017*rate)


def remeasure(source, guide, rate, *, origin=0):
    """Use a fixed physical neighbourhood instead of a track-dependent span."""
    rate, guide, origin = map(_integer, (rate, guide, origin))
    radius = probe_radius(rate)
    if (source.ndim != 2 or source.shape[1] != 2 or source.dtype.kind != "f"
            or origin < 0 or not origin <= guide < origin+len(source)):
        raise ValueError("Invalid stereo excerpt or source position")
    edge = guide-origin
    if edge < radius or edge+radius > len(source):
        return dict(status="incomplete", frame=None, trials=[])
    half = round(.3*rate)
    small, large = round(.0005*rate), round(.017*rate)
    # Only the second position is examined. Wide neighbour spacing
    # leaves the standard 65 ms radius unchanged on both sides.
    g = np.arange(-1, 3)*round(.135*rate)+half
    trials = []
    with local_fits():
        for delta in (0, -small, small, -large, large):
            start = edge+delta-half
            x = source[start:start+2*half]
            p = source_fronts(x, g, rate, mask=[False, True, False, False])[1]
            t = p["frame"]
            trials.append(dict(shift=delta, frame=None if t is None else int(t+origin+start),
                               method=p["reason"]))
    times = [p["frame"] for p in trials]
    if None in times:
        return dict(status="unconfirmed", frame=None, trials=trials)
    support = [min(times), max(times)]
    width = support[1]-support[0]
    stable = width*1_000_000 <= rate*250
    return dict(status="stable" if stable else "competing", trials=trials,
                frame=times[0] if stable else None, span_samples=width,
                corroborating_frames=support)


def reference(probe, bounds, rate):
    """Associate a raw feature with a measured candidate without pooling votes."""
    rate = _integer(rate)
    probe_radius(rate)
    result = dict(advisory_only=True, frame=None, supporting_windows=[])
    if probe["status"] != "stable":
        return dict(result, status=probe["status"])
    if len(bounds) < 2 or not all(bounds):
        return dict(result, status="incomplete")
    a, b = map(_integer, probe["corroborating_frames"])
    at = _integer(probe["frame"])
    if not 0 <= a <= at <= b or (b-a)*1_000_000 > 250*rate:
        raise ValueError("Invalid source support")
    left, right = a, b
    close = []
    near = []
    for i, group in enumerate(bounds):
        spans = []
        for t, lo, hi in group:
            t, lo, hi = map(_integer, (t, lo, hi))
            if not 0 <= lo <= t <= hi or (hi-lo)*1_000_000 > 250*rate:
                raise ValueError("Invalid observed span")
            spans.append(max(b, hi)-min(a, lo))
            if spans[-1]*1_000_000 <= 250*rate:
                left, right = min(left, lo), max(right, hi)
        if sum(d*1_000_000 <= 250*rate for d in spans) > 1:
            return dict(result, status="ambiguous")
        if min(spans)*1_000_000 <= 250*rate:
            close.append(i)
        if min(spans)*1_000_000 <= 3000*rate:
            near.append(i)
    if not close:
        return dict(result, status="source_only")
    if (right-left)*1_000_000 > 250*rate:
        return dict(result, status="ambiguous")
    if len(near) != len(bounds):
        return dict(result, status="separate", supporting_windows=close)
    # A guide for auditioning the same physical time in every excerpt.
    # Preserve the individual readings, including all disagreements.
    return dict(result, status="inspect", frame=at, supporting_windows=close,
                corroborating_frames=[left, right])
