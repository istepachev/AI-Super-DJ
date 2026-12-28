"""Source-only ordering for coverage checks before separator or stretch.

These measurements use a cheap mono novelty search in three bands. They are
not a recovered clock, a guarantee of audibility, or grounds to veto a deck.
The actual gain route and the post-stretch matches are still unknown.
"""
from __future__ import annotations

from numbers import Integral

from .pulse_preflight import local_counts, local_passed


def coverage_hint(beats, active, body, bass, upper):
    """Summarize interior positions. Zero denotes the overlap boundary."""
    if type(beats) is not int or not 1 <= beats <= 256:
        raise ValueError("Invalid overlap length")

    def indices(seq):
        vals = list(seq)
        if any(isinstance(i, bool) or not isinstance(i, Integral)
               or not 0 < i < beats for i in vals) or len(set(vals)) != len(vals):
            raise ValueError("Expected distinct interior beat numbers")
        return set(map(int, vals))

    audible = indices(active)

    def view(hits):
        matched = indices(hits) & audible
        gap, windows = local_counts(beats, audible, matched)
        missing = sorted(audible - matched)
        weak = [w["start_beat"] for w in windows if not w["passed"]]
        return dict(observed=sorted(matched), missing=missing, longest=gap,
                    weak=weak, flag=not local_passed(len(audible), len(matched), gap, windows))

    mid, low, high = map(view, (body, bass, upper))
    reasons = []
    level = "unrated"
    # Fewer than eight interior hits cannot establish a recurring family.
    # Require at least one full local window for any ranking.
    if beats >= 16 and len(audible) >= 8:
        if mid["flag"]:
            reasons.append("body_coverage")
        elif mid["longest"] == 8:
            reasons.append("body_at_limit")
        if low["observed"] and 2 * low["longest"] >= beats:
            reasons.append("long_low_gap")
        if mid["flag"] and high["flag"]:
            reasons.append("upper_also_weak")
            level = "first"
        else:
            level = "check" if reasons else "normal"
    return dict(beats=beats, active=sorted(audible), body=mid, bass=low, upper=high,
                priority=level, reasons=reasons, advisory_only=True)


def preview_coverage(audio, rate, boundaries):
    """Stereo excerpt and quarter boundaries in local seconds, end included."""
    import numpy as np
    from .derived_audio import derived_scope
    from .kick_grid import attack_events, repeated_attacks

    t = np.asarray(boundaries)
    x = np.asarray(audio)
    if (type(rate) is not int or not 16000 <= rate <= 192000 or x.ndim != 2
            or x.shape[1] != 2 or x.dtype.kind != "f" or not np.isfinite(x).all()
            or t.ndim != 1 or t.dtype.kind not in "iuf" or not 2 <= len(t) <= 257
            or not np.isfinite(t).all() or t[0] < 0 or t[-1] > len(x)/rate + 0.5/rate
            or np.any(np.diff(t.astype(float)) < .2)):
        raise ValueError("Invalid stereo excerpt or quarter boundaries")
    indices = np.rint(t.astype(float)*rate).astype(int)
    if indices[-1] > len(x):
        raise ValueError("Incomplete final interval")
    power = np.asarray([np.mean(x[i:j]**2, dtype=np.float64)
                        for i,j in zip(indices[:-1], indices[1:])])
    active = set(np.flatnonzero(power > max(1.e-12, max(power)*1.e-4))) - {0}
    count = len(indices)-1
    if count < 16 or len(active) < 8:
        return coverage_hint(count, active, (), (), ())

    def family(band):
        rows = attack_events(x, rate, t[1:-1], attack_band_hz=band)
        direct = repeated_attacks(rows)
        relative = repeated_attacks([{**r, "time": r["time"] - r["centre"]} for r in rows],
                                    tolerance_seconds=.0125)
        use = direct if len(direct) >= len(relative) else relative
        return [r["index"]+1 for r in use]

    with derived_scope():
        return coverage_hint(count, active, family((100, 1400)),
                             family((35, 180)), family((1500, 3500)))
