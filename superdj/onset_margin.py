"""Audit missing source contacts without changing the owner of the cell.

This supplementary pass never adjusts a beat clock, transfers percussion
labels or substitutes a provisional marker for a measured hit.
"""
from __future__ import annotations

from .onset_inspection import recheck_contact

BASE = (-4, 4)
CHECKS = (-5, 5, -6, 6)


def _origin(step, width):
    # Nearest even. Exactly reproducible independently of the song start.
    return round(step*width/32)


def _inside(value, width):
    return abs(value)*2 < width


def _check(guide, width, prior, rate):
    if (type(guide) is not int or guide < 0 or type(width) is not int or width < 64 or
            type(rate) is not int or not 32000 <= rate <= 192000 or
            (prior is not None and type(prior) is not int)):
        raise ValueError("Invalid source clock")


def observe(source, guide, width, prior, rate):
    """Measure relative to the original guide. A null record is a refusal.

    Use only after the central search is empty. Do not retry vetoed,
    conflicting, hand-picked, or already corroborated source clocks.
    """
    _check(guide, width, prior, rate)
    if guide >= len(source):
        raise ValueError("Guide outside stereo")
    if prior is not None and not _inside(prior-guide, width):
        return []
    entries = []
    for step in (*BASE, *CHECKS):
        if step == CHECKS[0] and not entries:
            break
        offset = _origin(step, width)
        shifted = guide+offset
        if not 0 <= shifted < len(source):
            continue
        if prior is not None and not _inside(prior-shifted, width):
            continue
        trial = recheck_contact(source, shifted, width, prior, rate)
        if trial is not None:
            entries.append([step, [trial["method"], int(trial["frame"]-guide),
                                    int(min(trial["trials"])-guide),
                                    int(max(trial["trials"])-guide)]])
    return entries


def assess(entries, width, prior, rate):
    """The prior and every observation are offsets on the *original* clock."""
    _check(0, width, prior, rate)
    if type(entries) is not list:
        raise ValueError("Expected displaced observations")
    if prior is not None and not _inside(prior, width):
        if entries:
            raise ValueError("Displaced reading after a prior left the cell")
        return {"status": "prior_outside"}
    if not entries:
        return {"status": "empty"}
    selected, escaped, order = {}, [], []
    # The original ownership must survive both half-millisecond clock
    # perturbations. A cut at the cell edge can itself produce a good onset.
    guard = 2*round(.0005*rate)
    edge = False
    for step, values in entries:
        if type(step) is not int or step not in (*BASE, *CHECKS) or step in order:
            raise ValueError("Unexpected or duplicate shift")
        order.append(step)
        method, hit, lo, hi = values
        shift = _origin(step, width)
        if (type(method) is not str or not method or
                any(type(t) is not int for t in (hit, lo, hi)) or
                not lo <= hit <= hi or (hi-lo)*4000 > rate or
                any(not _inside(t-shift, width) for t in (lo, hi)) or
                (prior is not None and not _inside(prior-shift, width))):
            raise ValueError("Incompatible shifted observation")
        if _inside(lo, width-guard) and _inside(hi, width-guard):
            selected[step] = values
        elif lo*2 > width+guard or hi*2 < -width-guard:
            escaped.append(step)
        else:
            edge = True
    if order != [k for k in (*BASE, *CHECKS) if k in order] or order[0] not in BASE:
        raise ValueError("Invalid observation sequence")
    info = {"outside": escaped}
    if edge:
        return dict(info, status="crosses_boundary")
    if not selected:
        return dict(info, status="outside")
    steps = [k for k in BASE if k in selected and 5*k//4 in selected]
    if not steps:
        return dict(info, status="unconfirmed")
    lower = min(m[2] for m in selected.values())
    upper = max(m[3] for m in selected.values())
    if (len({m[0] for m in selected.values()}) != 1 or
            (upper-lower)*4000 > rate):
        return dict(info, status="conflict")
    method, hit = selected[steps[0]][:2]
    return dict(info, status="source_only", method=method, offset=hit,
                bounds=[lower, upper], steps=list(selected))


def recheck_margin(source, guide, width, prior, rate):
    """Additional reading only when the central search gave no time."""
    entries = observe(source, guide, width, prior, rate)
    verdict = assess(entries, width, None if prior is None else prior-guide, rate)
    if verdict["status"] == "source_only":
        return dict(verdict, frame=guide+verdict["offset"], readings=entries)
