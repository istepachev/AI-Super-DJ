"""Cross-check a changed first-listen time on the original stereo clock.

Source-only proposals, independent layer checks and guide perturbations are
different evidence. A shifted guide is never a new context. Report absolute
sample positions alongside the unchanged primary observations. Nothing here
authorizes a stretch, a new downbeat, or a change to an approved cue.
"""
from __future__ import annotations

from collections import Counter
from numbers import Integral

import numpy as np

from .attack_glide import valid_glide
from .attack_ramp import VIEWS as SLOPE_VIEWS
from .attack_refinement import _support, audition
from .attack_sweep import valid_sweep
from .review_events import analyze_percussion
from .review_percussion import _check_inputs


def _integer(value):
    if not isinstance(value, Integral) or isinstance(value, bool):
        raise ValueError("Expected integer samples")
    return int(value)


def _baseline(cell):
    return [cell["first"], *cell["proposal"]["trials"], *cell["source_rechecks"]]


def inspect_crop(source, drums, guides, rows, rate, *, origin, beats_per_bar):
    """Measure changed cells twice more with the same unpadded audio.

    Only a paired proposal can request the extra searches. If the detector
    already returns a physical observation on one displaced clock, require
    an independent waveform, delay and four decoy checks there too.
    """
    rate, origin, meter = map(_integer, (rate, origin, beats_per_bar))
    if meter not in (3, 4) or origin < 0:
        raise ValueError("Invalid clock")
    g = _check_inputs(source, guides, rate, fast=True)
    cells = audition(source, g, rows, rate, drums=drums)
    delta = round(.010375 * rate)
    shifts = (-delta, delta)
    candidates = [c for c in cells if c["status"] == "paired_review"]
    result = dict(start=origin, stop=origin+len(source), rate=rate, beats_per_bar=meter,
                  phase_shifts=list(shifts), cells=cells)
    if not candidates:
        return result
    if g[0] < delta or g[-1]+delta >= len(source):
        for c in candidates:
            c["check"] = "insufficient_margin"
        return result
    for c in candidates:
        c["probes"] = []
    for shift in shifts:
        trial = analyze_percussion(source, drums, g+shift, rate, beats_per_bar=meter)
        other = audition(source, g+shift, trial, rate, drums=drums)
        for c in candidates:
            i = c["slot"]
            row, fresh = trial[i], other[i]
            t = fresh["first"]
            probe = dict(shift=shift, frame=t, status=fresh["status"], reason=row["reason"])
            c["probes"].append(probe)
            if t is None:
                continue
            if fresh["status"] == "paired_review":
                probe.update(trials=_baseline(fresh), method=fresh["proposal"]["method"],
                             drum_check=fresh["drum_check"], counts=_counts(fresh))
            elif (fresh["status"] == "unchanged" and row.get("event")
                  and row.get("frame") == t):
                proof = _support(source, drums, t, rate)
                if proof:
                    probe.update(trials=[t], drum_check=proof)
    for c in candidates:
        i = c["slot"]
        width = min(int(g[a]-g[a-1]) for a in (i, i+1) if 0 < a < len(g))
        if not all(p.get("trials") for p in c["probes"]):
            c["check"] = "unconfirmed_phase"
            continue
        trials = _baseline(c)+[t for p in c["probes"] for t in p["trials"]]
        span = max(trials)-min(trials)
        c["span_samples"] = span
        if any(2*(abs(t-int(g[i]))+delta) >= width for t in trials):
            c["check"] = "edge_of_cell"
        elif span*4000 > rate:
            c["check"] = "phase_disagreement"
        else:
            c["check"] = "repeated"
    return result


def _counts(cell):
    method = cell["proposal"]["method"]
    if method == "sustained_broadband":
        return [3, 6]
    if method == "glide":
        runs = [cell["proposal"], *cell["glide_rechecks"]]
        if (len(runs) != 3 or not all(valid_glide(run) for run in runs)
                or cell["source_rechecks"] != [v for run in runs[1:] for v in run["trials"]]):
            raise ValueError("Incomplete stereo glide measurements")
        return [4, 4, 4]
    if method == "bass_sweep":
        runs = [cell["proposal"], *cell["sweep_rechecks"]]
        if (len(runs) != 3 or not all(valid_sweep(run) for run in runs)
                or cell["source_rechecks"] != [v for run in runs[1:] for v in run["trials"]]):
            raise ValueError("Incomplete bass sweep records")
        return [3, 3, 3]
    if method == "slope_pair":
        runs = [cell["proposal"], *cell["slope_rechecks"]]
        if len(runs) != 3:
            raise ValueError("Incomplete ramp rechecks")
        for run in runs:
            views = run["views"]
            if (run["method"] != method
                    or [(v["order"], v["half_ms"]) for v in views] != list(SLOPE_VIEWS)
                    or sorted(v["frame"] for v in views) != sorted(run["trials"])
                    or sorted(v["end"] for v in views)[1] != run["end"]
                    or run["trials"][0] != run["frame"]
                    or sorted(run["trials"])[1] != run["frame"]
                    or not all(v["end"] > v["frame"] and v["strength"] >= 12.
                               and v["dominance"] >= 4. and v["gain"] >= 2.8
                               and v["cosine"] <= -.97 and v["imbalance"] <= .7
                               and v["body"]["growth"] >= 12. and v["body"]["share"] >= .62
                               and 40. <= v["body"]["frequency"] <= 1900.
                               and v["body"]["energy_ratio"] >= 3. for v in views)):
                raise ValueError("Incomplete slope measurements")
        if cell["source_rechecks"] != [v for run in runs[1:] for v in run["trials"]]:
            raise ValueError("Inconsistent slope measurements")
        return [3, 3, 3]
    if method == "noise_boundary":
        runs = [cell["proposal"], *cell["noise_rechecks"]]
        keys = {(order, cap) for order in (1, 2, 4) for cap in (35, 60)}
        if (len(runs) != 3 or any(
                run["method"] != method or len(run["views"]) != 6
                or len(run["gains"]) != 3 or not all(g >= 20 for g in run["gains"])
                or {(v["order"], v["cap"]) for v in run["views"]} != keys
                or sorted(v["frame"] for v in run["views"]) != sorted(run["trials"])
                or run["trials"][0] != run["frame"] for run in runs)
                or cell["source_rechecks"] != [v for run in runs[1:] for v in run["trials"]]):
            raise ValueError("Incomplete noise measurements")
        return [6, 6, 6]
    if method == "bass_slope":
        runs = [cell["proposal"], *cell["bass_rechecks"]]
        if len(runs) != 3:
            raise ValueError("Missing bass remeasurements")
        for run in runs:
            terms = [v[p]["frame"] for v in run["views"] for p in ("difference", "stereo")]
            terms.append(run["seed"]["frame"])
            if (run["method"] != method or len(terms) != 7 or
                    sorted(terms) != sorted(run["trials"]) or run["trials"][0] != run["frame"]):
                raise ValueError("Incomplete bass measurements")
        if cell["source_rechecks"] != [v for run in runs[1:] for v in run["trials"]]:
            raise ValueError("Inconsistent bass measurements")
        return [7, 7, 7]
    if method == "curvature":
        runs = [cell["proposal"], *cell["tone_rechecks"]]
        keys = {(alpha, short) for alpha in (.995, .97) for short in (False, True)}
        if (len(runs) != 3 or any(
                run["method"] != method or len(run["views"]) != 4 or len(run["corners"]) != 3
                or {(v["emphasis"], v["short"]) for v in run["views"]} != keys
                or {v["order"] for v in run["corners"]} != {3, 4, 5}
                or sorted(v["frame"] for v in run["views"]+run["corners"]) != sorted(run["trials"])
                or run["trials"][0] != run["frame"] for run in runs)
                or cell["source_rechecks"] != [v for run in runs[1:] for v in run["trials"]]):
            raise ValueError("Incomplete curvature measurements")
        return [7, 7, 7]
    if method == "tonal_rise":
        runs = [cell["proposal"], *cell["tone_rechecks"]]
        if (len(runs) != 3 or any(
                run["method"] != method or len(run["views"]) != len(run["trials"])
                or sorted(v["frame"] for v in run["views"]) != sorted(run["trials"])
                or {v["short"] for v in run["views"]} != {False, True}
                or not 2 <= len(run["trials"]) <= 4 for run in runs)
                or cell["source_rechecks"] != [v for run in runs[1:] for v in run["trials"]]):
            raise ValueError("Incomplete tonal measurements")
        return [len(v["trials"]) for v in runs]
    return [2, 3]


def _observations(c, rate):
    """Revalidate all timestamps, perturbations and negative controls."""
    if c.get("check") != "repeated":
        return []
    delta = round(.010375 * rate)
    counts = _counts(c)
    if (c["status"] != "paired_review"
            or [_integer(p["shift"]) for p in c["probes"]] != [-delta, delta]
            or len(c["source_rechecks"]) != sum(counts[1:])
            or len(c["proposal"]["trials"]) != counts[0]
            or c["proposal"]["trials"][0] != c["first"]):
        raise ValueError("Incomplete independent attack evidence")
    if c["proposal"]["method"] == "bass_sweep":
        runs = [c["proposal"], *c["sweep_rechecks"]]
        ends = [v["frame"]+v["length"] for run in runs for v in run["views"]]
        if any(run["rate"] != rate for run in runs) or (max(ends)-min(ends))*8000 > rate:
            raise ValueError("Invalid bass sweep clock")
    if c["proposal"]["method"] == "slope_pair":
        views = [v for m in (c["proposal"], *c["slope_rechecks"]) for v in m["views"]]
        stops = [_integer(v["end"]) for v in views]
        if ((max(stops)-min(stops))*8000 > rate
                or not all(round(.00022*rate) <= v["end"]-v["frame"] <= round(.0035*rate)
                           for v in views)):
            raise ValueError("Invalid end of attack")
    expected = [round(rate*dt) for dt in (-.017, .017, -.0005, .0005)]
    values = _baseline(c)
    for item in (c, *c["probes"]):
        proof = item["drum_check"]
        if (proof["rejected_shifts"] != expected or len(proof["matches"]) != 2
                or not abs(proof["broadband_delay"]["lag"])*8000 <= rate):
            raise ValueError("Invalid layer recheck")
        if item is not c:
            if item.get("method") in ("bass_slope", "curvature"):
                if item.get("counts") != [7, 7, 7]:
                    raise ValueError("Incomplete shifted slope measurements")
                length = 22
            elif item.get("method") == "glide":
                if item.get("counts") != [4, 4, 4]:
                    raise ValueError("Incomplete shifted glide measurements")
                length = 13
            elif item.get("method") in ("slope_pair", "bass_sweep"):
                if item.get("counts") != [3, 3, 3]:
                    raise ValueError("Incomplete shifted ramp measurements")
                length = 10
            elif item.get("method") == "noise_boundary":
                if item.get("counts") != [6, 6, 6]:
                    raise ValueError("Incomplete shifted noise measurements")
                length = 19
            elif item.get("method") == "tonal_rise":
                sizes = item.get("counts", [])
                if len(sizes) != 3 or not all(2 <= _integer(n) <= 4 for n in sizes):
                    raise ValueError("Incomplete shifted tonal measurements")
                length = 1 + sum(sizes)
            else:
                length = 1 if item["status"] == "unchanged" else (
                    10 if item.get("method") == "sustained_broadband" else 6)
            if (item["status"] not in ("unchanged", "paired_review")
                    or len(item["trials"]) != length or item["frame"] != item["trials"][0]):
                raise ValueError("Incomplete shifted evidence")
            values.extend(item["trials"])
    values = list(map(_integer, values))
    if (max(values)-min(values) != c["span_samples"]
            or c["span_samples"]*4000 > rate or c["first"] != c["proposal"]["frame"]):
        raise ValueError("Invalid spread of observed attacks")
    return values


def compare_crops(crops, points, rate, *, beats_per_bar):
    """Report review cues only when the original and three other crops agree.

    Never pool neighbouring subdivisions. A fifth contradicting measurement
    is distinct from an absent one. Keep every failure visible per context.
    """
    rate, meter = _integer(rate), _integer(beats_per_bar)
    n = len(points)
    if (len(crops) not in range(1, 6) or not n or n % 4 or meter not in (3, 4)
            or not 16000 <= rate <= 192000):
        raise ValueError("Invalid comparison shape")
    starts = [_integer(p["start"]) for p in crops]
    if len(set(starts)) != len(starts):
        raise ValueError("Duplicate crop")
    for p in crops:
        if (_integer(p["rate"]) != rate or _integer(p["beats_per_bar"]) != meter
                or len(p["cells"]) != n or not 0 <= p["start"] < _integer(p["stop"])):
            raise ValueError("Incompatible clock or crop")
    guides = [_integer(p["guide"]) for p in points]
    if any((b-a)*100 < 6*rate for a, b in zip(guides, guides[1:])):
        raise ValueError("Invalid guide spacing")
    cells = []
    for i, guide in enumerate(guides):
        if _integer(points[i]["slot"]) != i:
            raise ValueError("Wrong subdivision order")
        width = min(abs(guides[k]-guide) for k in (i-1, i+1) if 0 <= k < n)
        trials, votes, proposals, blockers, observed = [], [], [], [], []
        for j, p in enumerate(crops):
            c = p["cells"][i]
            start = starts[j]
            if (_integer(c["slot"]) != i or _integer(c["guide"])+start != guide
                    or not start <= guide < p["stop"]):
                raise ValueError("Mismatched source guide")
            if c["status"] in ("protected", "competing"):
                blockers.append(j)
            frame = c["first"]
            if frame is not None:
                frame = _integer(frame)+start
                if not start <= frame < p["stop"] or 2*abs(frame-guide) >= width:
                    raise ValueError("Out-of-range observation")
            if frame is not None:
                observed.append(frame)
            if c["status"] in ("source_only", "paired_review"):
                if frame is None:
                    raise ValueError("Missing review time")
                proposals.append(dict(context=j, frame=frame, status=c.get("check", c["status"])))
            samples = _observations(c, rate)
            if samples:
                for t in samples:
                    if (not 0 <= t < p["stop"]-start
                            or 2*(abs(t+start-guide)+round(.010375 * rate)) >= width):
                        raise ValueError("Trial outside common subdivision")
                    trials.append(t+start)
                votes.append((j, frame))
        span = max(trials)-min(trials) if trials else None
        frame = None
        if not proposals:
            status = "no_change"
        elif blockers:
            status = "protected_or_competing"
        elif len(crops) < 5:
            status = "insufficient_contexts"
        elif len(votes) < 4 or votes[0][0] != 0:
            status = "not_repeated"
        elif (max(trials+observed)-min(trials+observed))*4000 > rate:
            status = "disagreement"
        else:
            status = "repeatable_for_review"
            # Select an actual source sample. A guide cannot break a tie.
            firsts = [f for _, f in votes]
            frame = min(firsts, key=lambda a: (sum(abs(a-b) for b in firsts), a))
        cells.append(dict(slot=i, bar=1+i//(4*meter), beat=1+i//4%meter, subdivision=i%4,
                          guide=guide, primary=points[i]["frame"], status=status,
                          proposals=proposals, blocked=blockers, votes=[j for j, _ in votes],
                          span_samples=span, audition_frame=frame,
                          offset_us=None if frame is None else (frame-guide)*1.e6/rate))
    return dict(schema="stereo-attack-review-v1", advisory_only=True, cells=cells,
                counts=dict(Counter(c["status"] for c in cells)),
                per_subdivision=[sum(c["audition_frame"] is not None for c in cells[k::4])
                                 for k in range(4)],
                contexts=crops, scope="review only, not a new beat map or mix clearance")
