"""Bounds on the output samples of the isolated-transient fallback.

An individual output transient must respect its mapped source, its grid and
*each* measured primary view of the opposite deck. These are necessary
conditions only. A non-empty range does not prove that an attack exists.
"""
from __future__ import annotations

from math import ceil, floor, isfinite
from sys import float_info


def frame_range(target, grid, rate, frames, *, tolerance=.003, scale=1.,
                opposite=(), sparse=False):
    """Inclusive optimistic range, in deck-local integer output samples.

    Keep 3 ms for the source transfer even in the sparse route. Only the
    individual grid error shrinks in that route. Roundoff widens bounds only
    for this impossibility proof. Actual playback still uses the final tests.
    """
    if not (isfinite(grid) and isfinite(target) and isfinite(scale)
            and isfinite(tolerance) and tolerance > 0 and rate > 0 and frames > 0
            and all(isfinite(a) for a in opposite)):
        raise ValueError("Invalid projected attack clock")
    eps = 32*float_info.epsilon*max(1., abs(scale), abs(grid), abs(target/rate), frames/rate)
    grid_limit = tolerance/2 if sparse else tolerance
    lo = max(-grid_limit, max(opposite, default=0.)-tolerance)
    hi = min(grid_limit, min(opposite, default=0.)+tolerance)
    first = max(0, ceil(max(float(target)-rate*tolerance, (grid+lo)*rate)-eps*rate))
    last = min(frames-1, floor(min(float(target)+rate*tolerance, (grid+hi)*rate)+eps*rate))
    return (first, last) if first <= last else None


def paired_capacity(previous, transition, incoming, *, tolerance=.003):
    """Compare the isolated fallback's frozen source with a measured tail."""
    from .integrity import _timing_limit_exceeded
    from .kick_grid import measured_attack_side
    from .pulse_preflight import coverage_floor, paired_floor
    from .transition_quality import TransitionFailure

    if (transition.get("tempo_technique") != "shared_phase_sync" or not incoming
            or incoming.get("branch") != "isolated_peaks" or not incoming.get("projection")):
        return None
    if previous["id"] != transition["from"] or transition["beats"] != incoming["beats"]:
        raise ValueError("Inconsistent isolated attack clock")
    final = (previous.get("warp") or {}).get("post_render_transient_audit", {}).get("final")
    if not final or "measured" not in final:
        return None
    side, views, scale, _ = measured_attack_side(previous, "tail", tolerance)
    projection = incoming["projection"]
    rate, frames = projection["rate"], projection["frames"]
    beats = transition["beats"]
    expected = set(range(1, beats))-set(incoming["unknown_beats"])
    rows = projection["points"]
    if len(rows) != len(expected) or {i for i, _, _ in rows} != expected:
        raise ValueError("Incomplete isolated attack projection")

    def capacity(sparse):
        cap = set()
        for i, target, grid in rows:
            window = frame_range(target, grid, rate, frames, tolerance=tolerance,
                                 scale=scale, opposite=views.get(i, ()), sparse=sparse)
            if window is not None:
                cap.add(i)
        common = set(side) & cap
        floor = 8 if sparse else paired_floor(beats)
        limit = tolerance/2 if sparse else tolerance
        largest = max(map(abs, side.values()), default=0.)
        possible = (len(side) >= floor and len(cap) >= max(coverage_floor(beats-1), floor)
                    and len(common) >= (1 if sparse else floor)
                    and not _timing_limit_exceeded(largest, limit, reference_seconds=scale))
        return dict(possible=bool(possible), possible_beats=sorted(cap),
                    possible_common=sorted(common), excluded=sorted(expected-cap))

    dense, sparse = capacity(False), capacity(True)
    evidence = dict(stage="isolated sample limits before incoming stretch",
                    incoming_stretch_not_started=True, timing_gate_relaxed=False,
                    combined_wave_checked=False, output_measured=False, rate=rate,
                    dense=dense, sparse=sparse, measured_tail_beats=sorted(side))
    if not (dense["possible"] or sparse["possible"]):
        raise TransitionFailure(transition["from"], transition["to"],
                                "no adequate shared acoustic attack evidence on the "
                                "available incoming samples", evidence)
    return evidence
