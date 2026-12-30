"""An opt-in full percussion review on the actual prepared transition.

Keep the production clock and each possible listening focus distinct.
One excerpt, even when rechecked with multiple guide positions, cannot
supply independent stem contexts. Nothing in this module edits playback.
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction

import numpy as np

from .attack_displacement import deck_residuals, exact_projection
from .attack_review import inspect_crop
from .review_events import analyze_percussion


def review_chunk(source, layer, ticks, rate, meter, *, first_slot, start, stop):
    """Report source frames on the same origin as the prepared deck."""
    base = dict(first_slot=int(first_slot), count=len(ticks), advisory_only=True)
    if layer is None:
        return dict(base, unavailable="incomplete_layer")
    if np.shares_memory(source, layer) or np.array_equal(source, layer):
        return dict(base, unavailable="no_independent_layer")
    if not np.any(layer):
        return dict(base, unavailable="quiet_layer")
    rows = analyze_percussion(source, layer, ticks, rate, beats_per_bar=meter)
    report = inspect_crop(source, layer, ticks, rows, rate, origin=0, beats_per_bar=meter)
    evidence = []
    for i, (hit, cell) in enumerate(zip(rows, report["cells"], strict=True)):
        if hit["slot"] != i or cell["slot"] != i:
            raise ValueError("Inconsistent review slots")

        def at(frame):
            return None if frame is None else int(frame)+int(start)

        main = at(hit.get("frame"))
        focus = at(cell.get("secondary_review", {}).get("frame", cell["first"]))
        status = cell["status"]
        if focus is not None and not 0 <= focus < stop:
            status = "outside_clip"
        elif "secondary_review" in cell:
            status = "other_instrument"
        elif focus is None:
            status = "unconfirmed"
        evidence.append(dict(slot=int(first_slot)+i, guide=at(ticks[i]), primary=main,
                             method=hit["reason"], first=at(cell["first"]), focus=focus,
                             status=status, phase=cell.get("check"),
                             span=cell.get("span_samples")))
    return dict(base, points=evidence, phase_shifts=report["phase_shifts"])


def review_summary(chunks, cells, targets, anchors, rate):
    """Map new listening foci. Retain the former source verdict even on disagreement."""
    by_slot, disagreements = {}, []
    counts = Counter()
    for chunk in chunks:
        start = chunk["first_slot"]
        unavailable = chunk.get("unavailable")
        for i in range(chunk["count"]):
            s = start+i
            if s in by_slot or not 0 <= s < len(cells):
                raise ValueError("Overlapping source chunks")
            if unavailable:
                by_slot[s] = None
                counts[unavailable] += 1
                continue
            p = chunk["points"][i]
            if p["slot"] != s or cells[s][0] != p["guide"]:
                raise ValueError("Different source clocks for review and playback")
            by_slot[s] = p
            counts[p["status"]] += 1
            if (p["status"] != "outside_clip" and cells[s][3]
                    and cells[s][1] is not None and p["focus"] is not None
                    and abs(cells[s][1]-p["focus"])*4000 > rate):
                disagreements.append(s)
    if len(cells) != len(by_slot):
        raise ValueError("Incomplete review")
    # Use the same exact interpolation, but keep the result in a separate
    # table. The Boolean here means 'has an in-bounds listening focus'.
    query = []
    for i in range(len(cells)):
        p = by_slot[i]
        frame = p["focus"] if p else None
        query.append([cells[i][0], frame, p["status"] if p else "unavailable",
                      frame is not None, None])
    phases = exact_projection(query, targets, anchors)
    return dict(schema="audition-positions-v1", advisory_only=True, playback_changed=False,
                chunks=chunks, counts=dict(counts), different_from_primary=disagreements,
                exact_phase=phases, focus_per_division=[
                    sum(x is not None for x in phases[k::4]) for k in range(4)])


def readback(source, rendered, section, rate, observe):
    """Measure from the mapped sample, not the closest theoretical quarter."""
    review = section["advisory"]["audition"]
    phases, targets = review["exact_phase"], section["target_frames"]
    moves, weak, measured = [], [], []
    for chunk in review["chunks"]:
        for p in chunk.get("points", []):
            i = p["slot"]
            if phases[i] is None:
                continue
            pos = int(targets[i]) + Fraction(*phases[i])
            guess = round(pos)
            found = observe(source, rendered, p["focus"], guess, rate)
            if found is None:
                weak.append(i)
                continue
            frame, corr, margin = found
            if not np.isfinite([frame, corr, margin]).all():
                raise ValueError("Invalid review readback")
            moves.append([i, frame, frame-targets[i], None, True])
            measured.append([i, guess, frame, round(corr, 6), round(margin, 6)])
    delta = deck_residuals(dict(target_frames=targets, exact_phase=phases), moves, rate)
    return dict(advisory_only=True, playback_changed=False, no_distinct_match=weak,
                columns=["slot", "expected_nearest_frame", "deck_frame", "correlation", "margin"],
                matches=measured, residuals=delta,
                scope="listening foci only, no primary votes or clearance")
