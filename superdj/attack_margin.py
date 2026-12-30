"""Audit bright attacks at the edge of the deck readback aperture.

Keep the production clock and detector unchanged. When the measured source
attack is just outside its output aperture, challenge that same attack
using three *paired* probe centres on the source and deck. A separate
listening trial may preserve native samples at their actual signed phase.
Never fill a missing primary or silently count an edge probe as an ordinary
observation.
"""
from __future__ import annotations

import numpy as np

from .attack_preservation import _check, _identity, _verified_patch
from .attack_transport import _inputs
from .source_deck_fronts import measure_deck_fronts


def _probe(source, deck, src, dst, rate, marks, hit, *, restored=False):
    """Prove the two clocks describe the same absolute sample."""
    if ("source_front" not in hit or "matched_offset" not in hit
            or hit.get("correlation", 0) < .65 or "competing_offset" in hit):
        return
    phase = int(hit["source_front"]-src)
    sign = 1 if phase > 0 else -1
    pilot = round(.001*rate)*sign
    offset = hit["matched_offset"]
    if (not round(.010*rate) < abs(phase) <= round(.0105*rate)
            or max(abs(phase-t) for t in marks)*1000 > rate):
        return
    if restored:
        if (hit["method"] != "unobserved" or hit["offset"] is not None
                or offset != phase or hit["correlation"] != 1.):
            return
    elif (hit["method"] != "bright" or hit["offset"] != offset
          or abs(offset-phase)*4000 <= rate or abs(offset-phase)*100 > rate
          or _identity(source, deck, src, dst, phase, hit, rate, marks) is None):
        return
    witnesses = []
    for delta in (0, -round(.0005*rate)*sign, round(.0005*rate)*sign):
        centre = pilot+delta
        row = measure_deck_fronts(source, deck, [src+centre], [dst+centre], rate)[0]
        if (row["method"] != "bright" or row.get("source_front") != src+phase
                or row.get("matched_offset") != offset-centre or row["offset"] != offset-centre
                or row.get("correlation", 0) < hit["correlation"]):
            return
        identity = _identity(source, deck, src+centre, dst+centre, phase-centre,
                             row, rate, tuple(m-centre for m in marks))
        if identity is None:
            return
        witnesses.append(dict(centre=centre, absolute_frame=src+phase,
                              observed=dst+offset, row=row, views=identity))
    return witnesses


def _trial(source, deck, src, dst, rate, i, marks, baseline, reserve):
    before = _probe(source, deck, src[i], dst[i], rate, marks, baseline[i])
    if not before:
        return None, "unconfirmed_margin"
    centre = before[0]["centre"]
    x, y = src.copy(), dst.copy()
    x[i] += centre
    y[i] += centre
    if any((b-a)*1000 < 60*rate for side in (x, y) for a, b in zip(side, side[1:])):
        return None, "unsafe_spacing"
    local = measure_deck_fronts(source, deck, x, y, rate)
    if {k: v for k, v in local[i].items() if k != "index"} != {
            k: v for k, v in before[0]["row"].items() if k != "index"}:
        return None, "different_context"
    relative = sorted({t-centre for t in (0, *marks)})
    result, why = _verified_patch(source, deck, x, y, rate, i, relative, local[i],
                                  before, reserve=reserve)
    if not result:
        return None, why
    start, patch, entry, joins = result
    updated = deck.copy()
    updated[start:start+len(patch)] = patch
    recheck, why = _check(source, deck, updated, x, y, rate, local, {i: entry})
    if recheck is None:
        return None, why
    original_clock = measure_deck_fronts(source, updated, src, dst, rate)
    radius = round(.033*rate)
    for k, point in enumerate(dst):
        if i == k:
            continue
        a, b = max(0, point-radius), point+radius
        if original_clock[k] != baseline[k] or not np.array_equal(deck[a:b], updated[a:b]):
            return None, "changed_neighbour"
    after = _probe(source, updated, src[i], dst[i], rate, marks, original_clock[i],
                   restored=True)
    if not after:
        return None, "failed_recheck"
    # The translated readback coordinates never replace the production clock.
    entry.update(phase=entry["phase"]+centre, output_phase=entry["output_phase"]+centre,
                 method="paired_margin", marks=list(marks), after=after,
                 standard_after=original_clock[i], ordinary_observation=False)
    return (updated, entry, joins, original_clock), None


def review_margin(source, deck, source_frames, deck_frames, rate, groups, *, protected=()):
    """Try exactly one isolated, unprotected margin group per measurement."""
    src, dst, rate, groups, protect = _inputs(
        source, deck, source_frames, deck_frames, rate, groups, protected)
    if len(groups) != 1:
        raise ValueError("Provide one unresolved group and all protected indices")
    i, marks = next(iter(groups.items()))
    original = measure_deck_fronts(source, deck, src, dst, rate)
    report = dict(schema="margin-preservation-v1", candidate_only=True, cleared=False,
                  original=original, transferred=[], refused=[], joins=[])
    if i in protect:
        report["refused"].append(dict(index=i, reason="protected"))
        return deck, report
    result, why = _trial(source, deck, src, dst, rate, i, marks, original, protect | {i})
    if result is None:
        report["refused"].append(dict(index=i, reason=why))
        return deck, report
    updated, entry, joins, standard = result
    report.update(transferred=[entry], joins=joins, original_clock_after=standard)
    return updated, report
