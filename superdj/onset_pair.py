"""Evaluate *both* proposed subdivision clocks before stretching audio.

This compares two piecewise-linear forecasts against the same source
observations. The second uses actual proposed control frames, including
changes at adjacent slots. A common shift of both decks is still visible
in the single-deck errors. No output samples have been measured here.
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction

from . import onset_route as route
from .pulse_screen import _clock, _witness


def _timeline(cells, controls, y, rate):
    """Keep the original attacks, changing only the interpolation knots."""
    x = list(map(route._integer, controls))
    if len(x) != len(y) or len(cells)+1 != len(y):
        raise ValueError("Incomplete control timeline")
    original, changes = [], []
    for i, (tick, role, offset, delta) in enumerate(cells):
        tick, delta = route._integer(tick), route._integer(delta)
        if tick < 0 or delta and (not i or role != "drums"
                                  or abs(delta)*2000 > rate*23
                                  or offset is None or abs(delta-offset)*4000 > rate):
            raise ValueError("Opening, unmeasured or unrelated control")
        original.append([tick, role, offset, 0])
        if delta:
            changes.append(i)
    before = route.clock(original, [r[0] for r in original]+[x[-1]], y)
    after = route.clock(cells, x, y)
    result = []
    for a, b in zip(before, after, strict=True):
        if a["status"] == b["status"] == "measured":
            result.append(tuple(Fraction(*v["phase"]) for v in (a, b)))
        else:
            result.append(None)
    return result, changes


def _signed(value):
    return [value.numerator, value.denominator]


def _difference(a, b):
    if a is not None and b is not None:
        return b[0]-a[0], b[1]-a[1]


def _compare(series, rate, alerts):
    counts, records = Counter(), []
    for i, pair in enumerate(series):
        if pair is None:
            counts["unknown"] += 1
            records.append(None)
            continue
        x, y = pair
        counts["measured"] += 1
        counts["old_on_grid"] += abs(x)*4000 <= rate
        counts["on_grid"] += abs(y)*4000 <= rate
        counts["old_over_3ms"] += abs(x)*1000 > 3*rate
        counts["over_3ms"] += abs(y)*1000 > 3*rate
        counts["gained"] += abs(y)*4000 <= rate < abs(x)*4000
        lost = abs(x)*4000 <= rate < abs(y)*4000
        counts["lost"] += lost
        if lost or abs(y)*1000 > 3*rate or (abs(y)-abs(x))*4000 > rate:
            alerts.add(i)
        records.append([_signed(x), _signed(y)])
    return dict(counts=dict(counts), phases=records)


def compare_controls(left, right, shared, rate):
    """Use complete source/deck clocks, including their closing sample.

    Each side holds (cells, source_frames) with cells in onset_route.clock
    format. An unconfirmed event never becomes a zero-offset hit.
    """
    rate = route._integer(rate)
    clock = list(map(route._integer, shared))
    if not 16000 <= rate <= 192000 or not clock or clock[0] < 0:
        raise ValueError("Invalid shared clock")
    y = [t-clock[0] for t in clock]
    a, left_slots = _timeline(*left, y, rate)
    b, right_slots = _timeline(*right, y, rate)
    # Bass and other attacks remain visible individually but must not
    # stand in for a common drum onset on the two-deck clock.
    delta = [_difference(x, z) if p[1] == q[1] == "drums" else None
             for x, z, p, q in zip(a, b, left[0], right[0], strict=True)]
    alerts = set()
    observations = {k: _compare(values, rate, alerts)
                    for k, values in (("a", a), ("b", b), ("b_minus_a", delta))}
    return dict(schema="pair-control-preview-v1", rate=rate,
                playback_changed=False, advisory_only=True, combined_wave_checked=False,
                columns=["original_grid", "proposed_controls"], unit="fractional_samples",
                slots=len(a), shifted=dict(a=left_slots, b=right_slots),
                check_slots=sorted(alerts), observations=observations)


def _probe(report, frames, ticks, rate):
    from .pulse_screen import _integer
    data = report.get("phase_probe")
    if not data or data["status"] == "insufficient_margin":
        return None
    scan = report["contexts"][0]
    start = _integer(scan["start"])
    delta = round(rate*.010375)
    if (data["status"] != "measured" or _integer(data["rate"]) != rate
            or _integer(data["window_start_frame"]) != start
            or data["shift_samples"] != [-delta, delta]
            or len(data["cells"]) != len(frames)):
        raise ValueError("Incompatible phase evidence")
    uncertain = []
    for i, (t, cell) in enumerate(zip(frames, data["cells"], strict=True)):
        if (_integer(cell["slot"]) != i or cell["original"] != scan["rows"][i].get("frame")):
            raise ValueError("Probe disagrees with primary observation")
        if t is None:
            continue
        values = [cell[k] for k in ("earlier", "original", "later")]
        if (cell["status"] != "stable" or None in values
                or any(cell.get("additional", {}).values())):
            uncertain.append(i)
            continue
        positions = [start+_integer(p) for p in values]
        if (min(positions) < start or max(positions) >= scan["stop"]
                or max(positions)-min(positions) != _integer(cell["span_samples"])):
            raise ValueError("Inconsistent phase bounds")
        width = min(abs(ticks[i]-ticks[k]) for k in (i-1, i+1) if 0 <= k < len(ticks))
        other = [ctx["start"]+_integer(ctx["rows"][i]["frame"]) for ctx in report["contexts"]
                 if ctx["rows"][i].get("frame") is not None]
        times = [t, *positions, *other]
        if ((max(times)-min(times))*4000 > rate or
                2*(abs(positions[1]-ticks[i])+delta) >= width):
            uncertain.append(i)
    return uncertain


def _prepare(report, y, rate):
    """Bind the plan to the same observations validated by screen_pair."""
    q, ticks = _clock(report["quarter_frames"], report.get("subdivision_frames"))
    frames = list(_witness(report, ticks))
    control = report["control_preview"]
    x = list(map(route._integer, control["source_frames"]))
    if (not x or control["schema"] != "percussion-controls-v1" or not control["advisory_only"]
            or control["playback_changed"] is not False or report["rate"] != rate
            or x[-1] != q[-1] or list(map(route._integer, control["target_frames"])) != y or len(x) != len(y)
            or len(ticks) != len(y)-1 or len(control["decisions"]) != len(ticks)
            or control["contexts"] != len(report["contexts"])):
        raise ValueError("Unrelated source or target clock")
    selected = {}
    vetoes = {k for k, _ in control["vetoes"]}
    for index, shift, method in control["selected"]:
        i = route._integer(index)
        if (i in selected or not 0 < i < len(ticks) or i in vetoes
                or control["decisions"][i] != "supported" or not method
                or control["contexts"] < 5 or control["evidence_count"][i] < 4):
            raise ValueError("Unverified control")
        first = report["contexts"][0]
        hit = first["rows"][i]
        if (not hit["event"] or hit["event"]["method"] != method
                or first["start"]+route._integer(hit["frame"]) != x[i]):
            raise ValueError("Changed source landmark")
        selected[i] = route._integer(shift)
    cells = []
    for i, (tick, frame) in enumerate(zip(ticks, frames, strict=True)):
        if ((i in selected) != (control["decisions"][i] == "supported")
                or (i in selected and frame is None)):
            raise ValueError("Missing or fabricated control")
        cells.append([tick, "unconfirmed" if frame is None else "drums",
                      None if frame is None else frame-tick, selected.get(i, 0)])
    return (cells, x), _probe(report, frames, ticks, rate)


def inspect_pair(outgoing, incoming, target, *, target_subdivision_frames=None):
    """Additional diagnostics after verifying both complete reviews in screen_pair."""
    if (outgoing["role"] != "tail" or incoming["role"] != "head"
            or outgoing["source_sha256"] == incoming["source_sha256"]):
        raise ValueError("Expected distinct outgoing and incoming sources")
    if any(v["control_preview"].get("unavailable") for v in (outgoing, incoming)):
        return dict(unavailable="short_interval", advisory_only=True, playback_changed=False)
    grid, ticks = _clock(target, target_subdivision_frames)
    y = [*ticks, grid[-1]]
    rate = route._integer(outgoing["rate"])
    a, p = _prepare(outgoing, y, rate)
    b, q = _prepare(incoming, y, rate)
    result = compare_controls(a, b, y, rate)
    result["unstable_probes"] = dict(a=p, b=q)
    result["probe_complete"] = p is not None and q is not None
    if result["probe_complete"]:
        from .onset_subset import shortlist
        result["guarded"] = shortlist(a, b, y, rate, veto=(p, q))
    result["check_slots"] = sorted(set(result["check_slots"]) | set(p or []) | set(q or []))
    return result
