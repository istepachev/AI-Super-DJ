"""Conservative deck preview for events missing from the bright-front pass.

The nominal time comes only from the signed source clock. This pass never
uses a finished master, a label, or a nearby measured peak to set that
time. Each accepted operation moves both channels of a bounded cell by
the same number of samples. Nothing is written to the original deck.
"""
from __future__ import annotations

from collections import Counter
import math

import numpy as np

from . import attack_transport as transfer
from . import onset_route as route
from .sample_locked_deck import locate_preserved_attack
from .source_deck_fronts import measure_deck_fronts


def _db(left, right):
    def power(x):
        return max(1.e-16, float(np.mean(x.astype(float)**2)))

    return 10*math.log10(power(right)/power(left))


def _delay(source, deck, row, rate, *, spectrum=False):
    """Five blind searches and two local lengths, all on the same event."""
    frame, target = row["source"], row["target"]
    test = route.isolated(source, deck, frame, target, rate)
    bounds = test["stable_range"]
    if bounds is None:
        return None, "unstable"
    prior = route.residual(row, bounds)
    if max(map(abs, prior))*4000 <= rate:
        return None, "already_aligned"
    if min(map(abs, prior))*4000 <= rate or max(map(abs, prior))*2000 > rate*19:
        return None, "uncertain_shift"
    # A narrow filtered match alone is insufficient for moving both channels.
    votes = []
    for obs in test["observations"]:
        if obs["probe"]["status"] != "direct":
            return None, "weak_direct"
        for group in obs["probe"]["direct"]:
            votes.extend(v[0]+obs["delta"] for v in group if v[3])
    windows = transfer._windows(source, deck, frame, target, rate)
    slopes = [w for w in windows if w["order"] == 1]
    clear = [w["shift"] for w in windows if w["score"] >= .55 and w["gap"] >= .15]
    joint = votes+clear
    extra = {}
    if len(slopes) != 2 or any(w["score"] < .72 or w["gap"] < .15 for w in slopes):
        if not spectrum:
            return None, "weak_derivative" if windows else "edge"
        from .onset_spectrum import stereo_witness
        challenge = stereo_witness(source, deck, frame, target, rate)
        if challenge is None:
            return None, "weak_derivative" if windows else "edge"
        extra["spectral_before"] = challenge
        joint.extend(challenge["span"])
    if (max(joint)-min(joint))*4000 > rate:
        return None, "rival"
    shift = sorted(votes)[len(votes)//2]
    error = route.residual(row, [min(joint)-shift, max(joint)-shift])
    if max(map(abs, error))*4000 > rate:
        return None, "uncertain_rounding"
    return dict(shift=shift, observed=bounds, witnesses=windows,
                votes=sorted(Counter(votes).items()), **extra), None


def _patch(deck, grid, i, target, shift, guards, rate):
    # The midpoint boundaries belong to neither edit. Protect any extra
    # contact, including one in a neighbouring cell, before blending.
    lo = (grid[i-1]+grid[i]+1)//2
    hi = (grid[i]+grid[i+1])//2
    guard = round(.015*rate)
    for t in guards:
        if lo-guard < t < hi+guard:
            if t < target:
                lo = max(lo, t+guard)
            else:
                hi = min(hi, t-guard)
    if min(target-lo, hi-1-target, target+shift-lo, hi-1-target-shift) < .034*rate:
        return None, "short_cell"
    segment = deck[lo:hi]
    changed, joins = transfer._blend(segment, rate, [(target+shift-lo, target-lo)])
    if changed is None or len(joins) != 2:
        return None, "join"
    if (not np.isfinite(changed).all() or np.max(np.abs(changed)) >= 1. or
            not np.array_equal(segment[:guard//2], changed[:guard//2]) or
            not np.array_equal(segment[-guard//2:], changed[-guard//2:])):
        return None, "boundary"
    delta = _db(segment, changed)
    if abs(delta) > 1.:
        return None, "local_gain"
    for seconds in (.003, .005, .010):
        length = round(rate*seconds)
        before = deck[target+shift-length:target+shift+length]
        if (not np.array_equal(changed[target-lo-length:target-lo+length], before)
                or locate_preserved_attack(changed, before, target-lo, round(.012*rate)) != target-lo):
            return None, "samples"
    return (lo, hi, changed, dict(start=lo, stop=hi, db=delta, joins=joins)), None


def _limits(rows, grid, seen, avoid, extra):
    """Preserve all known competing contacts, locks and measured bright fronts."""
    frozen = set(avoid)
    guards = set(extra)
    for i, w in enumerate(seen, 1):
        if w["offset"] is not None or "competing_offset" in w:
            frozen.add(i)
            for name in ("offset", "matched_offset", "competing_offset"):
                if w.get(name) is not None:
                    guards.add(grid[i]+int(w[name]))
    for row in rows:
        i = row["slot"]
        if i in frozen or row["role"] != "drums":
            guards.add(grid[i])
            if row["target"] is not None:
                guards.add(row["target"])
    return frozen, guards


def preview(source, deck, cells, source_frames, output_frames, rate, *, protected, contacts, check_aperture=False, check_bands=False):
    """Try corrections only on single, witnessed drum onsets.

    Cells are (original tick, role, source offset, approved control change).
    Include all manual, secondary, disputed, clipped and already repaired
    slots in protected. Contacts are other guarded absolute output samples.
    Both lists are mandatory. With check_aperture, test a newly observed
    bright attack against the *unedited* deck before accepting the preview.
    With check_bands, run independent left/right band tests on a weak
    derivative before and after the edit. Never use as a render decision.
    """
    if type(check_bands) is not bool:
        raise ValueError("Expected an explicit spectral control")
    if type(check_aperture) is not bool:
        raise ValueError("Expected an explicit aperture control")
    rows = route.clock(cells, source_frames, output_frames)
    grid = list(map(route._integer, output_frames))
    x = list(map(route._integer, source_frames))
    rate = route._integer(rate)
    fixed = {route._integer(i) for i in protected}
    limits = {route._integer(t) for t in contacts}
    if (rate < 32000 or x[-1] > len(source) or grid[-1] != len(deck) or
            not fixed <= set(range(len(cells))) or any(not 0 <= t < len(deck) for t in limits)):
        raise ValueError("Invalid input bounds")
    # Full-scale samples are a rejection for this entire deck. Account for
    # every slot without attempting a repair or normalizing the input.
    if (deck.ndim == 2 and deck.shape[1] == 2 and deck.dtype.kind == "f"
            and deck.size and np.max(np.abs(deck)) == 1.
            and np.isfinite(deck).all() and not np.shares_memory(source, deck)):
        if (source.ndim != 2 or source.shape[1] != 2 or source.dtype.kind != "f"
                or not np.isfinite(source).all() or len(grid) < 3
                or any(b-a < .060*rate for points in (x, grid)
                       for a, b in zip(points[1:-1], points[2:-1]))):
            raise ValueError("Invalid source or subdivision clock")
        refused = [[i, "protected" if i in fixed else "input_peak"]
                   for i, row in enumerate(rows)
                   if i and row["role"] == "drums" and row["status"] == "measured"]
        return deck.copy(), dict(schema="subdivision-preview-v1", candidate_only=True,
                                 cleared=False, protected=sorted(fixed), changed=[],
                                 refused=refused, full_scale=int(np.count_nonzero(np.abs(deck) == 1.)),
                                 counts=dict(Counter(reason for _, reason in refused)),
                                 attempted_db=0., db=0.)
    src, dst, _, _, _ = transfer._inputs(source, deck, x[1:-1], grid[1:-1], rate, {}, ())
    seen = measure_deck_fronts(source, deck, src, dst, rate)
    fixed, guards = _limits(rows, grid, seen, fixed, limits)
    output = deck.copy()
    report = dict(schema="subdivision-preview-v1", candidate_only=True, cleared=False,
                  changed=[], refused=[], counts={}, protected=sorted(fixed))
    counts = Counter()

    def refuse(i, why):
        counts[why] += 1
        report["refused"].append([i, why])

    for i, row in enumerate(rows):
        if not i or row["role"] != "drums" or row["status"] != "measured":
            continue
        if i in fixed:
            refuse(i, "protected")
            continue
        if 2*abs(row["target"]-grid[i]) >= min(grid[i+1]-grid[i], grid[i]-grid[i-1]):
            refuse(i, "outside_cell")
            continue
        evidence, reason = _delay(source, deck, row, rate, spectrum=check_bands)
        if reason:
            refuse(i, reason)
            continue
        target = row["target"]
        # A late neighbour can spill into this cell even without a lock.
        neighbours = {w["target"] for k, w in enumerate(rows)
                      if k != i and w["target"] is not None}
        draft, reason = _patch(deck, grid, i, target, evidence["shift"],
                               guards | neighbours, rate)
        if reason:
            refuse(i, reason)
            continue
        low, high, segment, note = draft
        output[low:high] = segment
        report["changed"].append(dict(slot=i, target=target, **evidence, **note))
    # Recheck the full deck after adjacent edits. If a rollback changes
    # another decision, make another pass. Each retry removes a proposal.
    while report["changed"]:
        updated = measure_deck_fronts(source, output, src, dst, rate)
        # A newly audible bright attack can be a different instrument. Do
        # not mix it into the original denominator or discard unrelated
        # work. Restore the implicated cells and repeat every guard.
        changed = {i for i, (a, b) in enumerate(zip(seen, updated, strict=True), 1)
                   if a != b and (a["offset"] is not None or b["offset"] is not None
                                  or "competing_offset" in a or "competing_offset" in b)}
        if check_aperture:
            from .onset_aperture import confirm
            for entry in report["changed"]:
                i = entry["slot"]
                entry.pop("supplementary", None)
                if i not in changed:
                    continue
                extra = confirm(source, deck, output, x, grid, rows[i], entry,
                                seen[i-1], updated[i-1], rate)
                if extra is not None:
                    entry["supplementary"] = extra
                    changed.remove(i)
        if changed:
            slots = {entry["slot"] for entry in report["changed"]}
            # An unexplained change outside the patches is a full veto.
            reject = changed if changed <= slots else slots
            for entry in report["changed"]:
                if entry["slot"] in reject:
                    lo, hi = entry["start"], entry["stop"]
                    output[lo:hi] = deck[lo:hi]
                    refuse(entry["slot"], "new_contact" if changed <= slots else "changed_neighbour")
            report["changed"] = [v for v in report["changed"] if v["slot"] not in reject]
            continue
        accepted = []
        for entry in report["changed"]:
            i = entry["slot"]
            row = rows[i]
            z = route.isolated(source, output, row["source"], row["target"], rate)
            after = z["stable_range"]
            if "spectral_before" in entry and after is not None:
                from .onset_spectrum import stereo_witness
                proof = stereo_witness(source, output, row["source"], row["target"], rate)
                prior = entry["spectral_before"]
                if proof is not None and set(prior["bands"]) <= set(proof["bands"]):
                    span = [*after, *proof["span"], *(t-entry["shift"] for t in prior["span"])]
                    if ((max(span)-min(span))*4000 <= rate
                            and max(map(abs, route.residual(row, [min(span), max(span)])))*4000 <= rate):
                        entry["spectral_after"] = proof
                    else:
                        after = None
                else:
                    after = None
            if after is None or max(map(abs, route.residual(row, after)))*4000 > rate:
                output[entry["start"]:entry["stop"]] = deck[entry["start"]:entry["stop"]]
                refuse(i, "remeasure")
                continue
            entry["after"] = after
            accepted.append(entry)
        if len(accepted) == len(report["changed"]):
            break
        report["changed"] = accepted
    gain = _db(deck, output)
    if abs(gain) > .10:
        for entry in report["changed"]:
            refuse(entry["slot"], "deck_gain")
        output = deck.copy()
        report["changed"] = []
    report.update(counts=dict(counts), attempted_db=gain, db=_db(deck, output))
    return output, report
