"""Cross-check a disputed source clock against the actual stereo signal.

A shifted guide and a shifted sound are different controls. At each of
five physical translations of the sound, run all five guide placements.
Use a *single* 250 microsecond span across the 25 restored samples, not
independent distances to the central sample. Never move a playback mark.
"""
from __future__ import annotations

from .pulse_consensus import _integer
from .pulse_recheck import probe_radius, reference, remeasure


def _shifts(rate):
    probe_radius(rate)
    small, large = round(.0005*rate), round(.017*rate)
    return 0, -small, small, -large, large


def measure(source, guide, rate, *, origin=0):
    """Report each detected frame relative to the fixed, unshifted guide."""
    guide, rate, origin = map(_integer, (guide, rate, origin))
    radius = probe_radius(rate)
    if (source.ndim != 2 or source.shape[1] != 2 or source.dtype.kind != "f"
            or origin < 0 or not origin <= guide < origin+len(source)):
        raise ValueError("Invalid original stereo or guide")
    results = []
    for move in _shifts(rate):
        start = guide-origin-radius-move
        if start < 0 or start+2*radius > len(source):
            results.append([move, []])
            continue
        clip = source[start:start+2*radius]
        report = remeasure(clip, radius, rate)
        results.append([move, [[trial["shift"], None if trial["frame"] is None
                                else trial["frame"]-radius, trial["method"]]
                               for trial in report["trials"]]])
    return results


def decide(trials, guide, rate, windows):
    """Use only the candidate bounds and tests, without a preferred answer.

    windows contains one list per observation, each entry is an absolute
    (sample, low, high, passed_displacement_control) tuple. Empty windows
    stay incomplete. The result is a listening recommendation only.
    """
    guide, rate = _integer(guide), _integer(rate)
    shifts = _shifts(rate)
    limit = 250*rate//1_000_000
    radius = probe_radius(rate)
    if (guide < 0 or len(windows) < 2 or len(trials) != len(shifts)):
        raise ValueError("Expected five translations and at least two windows")
    bounds, tested = [], []
    for group in windows:
        spans, checked = [], []
        for t, lo, hi, passed in group:
            t, lo, hi = map(_integer, (t, lo, hi))
            if not (0 <= lo <= t <= hi and hi-lo <= limit and type(passed) is bool):
                raise ValueError("Invalid support or control")
            spans.append((t, lo, hi))
            checked.append(passed)
        bounds.append(spans)
        tested.append(checked)
    restored, original, displaced = [], [], []
    missing = outside = 0
    for (move, probes), shift in zip(trials, shifts, strict=True):
        if _integer(move) != shift or (probes and len(probes) != len(shifts)):
            raise ValueError("Incomplete translation plan")
        if not probes:
            outside += 1
            continue
        for (perturb, value, method), expected in zip(probes, shifts, strict=True):
            if _integer(perturb) != expected or not isinstance(method, str) or not method:
                raise ValueError("Invalid guide challenge")
            if value is None:
                missing += 1
                continue
            value = _integer(value)
            if not -radius <= value < radius or guide+value-shift < 0:
                raise ValueError("Invalid measurement")
            (displaced if shift else original).append(value)
            restored.append(value-shift)
    base = dict(advisory_only=True, frame=None, checked=[], supporting=[],
                n=len(restored), outside=outside, missing=missing)
    if outside:
        return dict(base, status="edge")
    if missing:
        return dict(base, status="unobserved")
    lo, hi = min(restored), max(restored)
    base.update(span=[lo, hi])
    if max(original)-min(original) > limit:
        return dict(base, status="competing")
    if any(abs(x-y) <= limit for x in displaced for y in original):
        return dict(base, status="stationary")
    if hi-lo > limit:
        return dict(base, status="inconsistent")
    probe = dict(status="stable", frame=guide+original[0],
                 corroborating_frames=[guide+lo, guide+hi])
    claim = reference(probe, bounds, rate)
    base.update(supporting=claim["supporting_windows"])
    if claim["status"] != "inspect":
        return dict(base, status=claim["status"])
    for i in base["supporting"]:
        if any(ok and max(high, guide+hi)-min(low, guide+lo) <= limit
               for (_, low, high), ok in zip(bounds[i], tested[i], strict=True)):
            base["checked"].append(i)
    base["frame"] = claim["frame"]
    return dict(base, status="controlled" if base["checked"] else "stereo_only")
