"""An explicit preview of native stereo attacks in a pitch-preserving deck.

Use the same recording only. The caller supplies the source clock, deck
clock, all known contacts in each requested cell and all forbidden cells.
No phase averaging, per-channel delays, generated sounds or tempo changes.
The method is independent of the integer-only translation trial.
"""
from __future__ import annotations

import numpy as np

from .attack_transport import _inputs
from .sample_locked_deck import locate_preserved_attack
from .source_deck_fronts import _match, measure_deck_fronts


def _brief(x, y, at, target, phase, marks, shifts, rate):
    """Check a short broadband edge when the longer tail differs.

    The initial detector must still have its two duration matches. Require
    the left, right and joint fits at every labelled contact, in both the
    first and second differences. No support from one good channel alone.
    """
    centres = sorted({0, phase, *marks})
    if (max(centres)-min(centres))*1000 > rate:
        return
    pre, radius, sep = [round(s*rate) for s in (.0007, .024, .00045)]
    proof = []
    for mark in centres:
        for duration in (.002, .0025):
            post = round(duration*rate)
            for order in (1, 2):
                start, stop = at+mark-pre-order, at+mark+post
                left, right = target+mark-pre-order-radius, target+mark+post+radius
                if start < 0 or left < 0 or stop > len(x) or right > len(y):
                    return
                a = np.diff(x[start:stop].astype(float), n=order, axis=0)
                b = np.diff(y[left:right].astype(float), n=order, axis=0)
                votes = []
                for lane in (slice(None), slice(1), slice(1, 2)):
                    pos, score, other = _match(b[:, lane], a[:, lane], sep)
                    shift, margin = int(pos-radius), score-other
                    if (score < .70 or margin < .25 or abs(shift) >= radius
                            or abs(shift-shifts[0])*20000 > rate):
                        return
                    shifts.append(shift)
                    votes.append([shift, score, margin, True])
                proof.append(dict(post=post, views=votes, mark=mark, order=order))
    if (max(shifts)-min(shifts))*4000 <= rate:
        return proof


def _identity(x, y, at, target, phase, row, rate, marks=()):
    """Match the physical front in both channels and the joint image.

    The ordinary stereo detector already requires two durations. Repeat
    with a wider search, different end points and separate channels. A
    strong rival in either channel vetoes the entire group. Weak matches
    cannot be counted as votes.
    """
    repeated = row["method"] == "recurring" and row.get("support", 0) >= 3
    if ((row["method"] != "bright" and not repeated) or "matched_offset" not in row
            or "competing_offset" in row or row.get("correlation", 0) < .65):
        return
    shifts = [row["offset"] - phase, row["matched_offset"] - phase]
    witness = []
    count = 0
    pre, radius, sep = [round(s*rate) for s in (.0007, .017, .00045)]
    for duration in (.003, .005, .009, .014):
        post = round(duration*rate)
        start, stop = at+phase-pre, at+phase+post
        left, right = target+phase-pre-radius, target+phase+post+radius
        if start < 1 or left < 1 or stop > len(x) or right > len(y):
            return
        a = np.diff(x[start-1:stop].astype(float), axis=0)
        b = np.diff(y[left-1:right].astype(float), axis=0)
        votes = []
        for lane in (slice(None), slice(1), slice(1, 2)):
            pos, score, other = _match(b[:, lane], a[:, lane], sep)
            shift, margin = int(pos-radius), score-other
            if (score >= .55 and margin >= .15
                    and abs(shift-shifts[0])*4000 > rate):
                return
            valid = score >= .65 and margin >= .08 and abs(shift) < radius
            if valid:
                shifts.append(shift)
            votes.append([shift, score, margin, valid])
        count += int(all(v[-1] for v in votes))
        witness.append(dict(post=post, views=votes))
    if (max(shifts)-min(shifts))*4000 > rate:
        return
    if count < (3 if repeated else 2):
        if repeated or count != 1 or not marks:
            return
        short = _brief(x, y, at, target, phase, marks, shifts, rate)
        if not short:
            return
        witness.extend(short)
    return witness


def _join(old, raw, start, stop, width, entering):
    """Choose one low-cost, coherent equal-power join for *both* channels."""
    if stop-start < 2*width+8:
        return
    indices = np.arange(start+width, stop-width+1)

    def smooth(signal):
        cs = np.r_[0., np.cumsum(np.sum(signal, axis=1), dtype=np.float64)]
        return (cs[indices+width]-cs[indices-width])/(4*width)

    a, b, joint = smooth(old*old), smooth(raw*raw), smooth(old*raw)
    alignment = np.clip(joint/np.sqrt(1.e-24+a*b), -1., 1.)
    power = a+b
    gap = np.maximum(0., power-2*joint)
    cost = (gap+.0005*power+.001)*np.sqrt((gap+.00025)/(power+.00025))
    acceptable = (alignment >= 0.) | (power < .0004)
    if not acceptable.any():
        return
    idx = int(np.argmin(np.where(acceptable, cost, np.inf)))
    center, correlation = int(indices[idx]), float(alignment[idx])
    p, q = center-width, center+width
    ramp = .5-.5*np.cos(np.linspace(0, np.pi, 2*width))
    if not entering:
        ramp = ramp[::-1]
    first, second = old[p:q], raw[p:q]
    gain = np.minimum(1.22, 1./np.sqrt(1.-2.*ramp*(1.-ramp)*(1.-max(0., correlation))))
    blend = ((first*(1.-ramp[:, None]) + second*ramp[:, None])*gain[:, None]).astype(old.dtype)
    level = float(np.mean(blend.astype(float)**2))
    peak = float(np.max(np.abs(blend)))
    average = float(power[idx]/2)
    if ((average > 1.e-5 and not .49*average <= level <= 2*average)
            or peak > 1.17*max(np.max(abs(first)), np.max(abs(second)))+.0001):
        return
    return p, q, blend, dict(correlation=correlation, before=average, after=level,
                             peak=peak, passed=True)


def _patch(raw, old, center, marks, rate, *, full_window=False):
    """Retain the entire measured core with a guard on each side.

    Prefer a longer smooth fade. If one pair fails a level or slope test,
    try another eligible pair using the same volume and continuity limits.
    """
    if raw.shape != old.shape:
        return None, "clipped"
    a, b = [float(np.mean(z.astype(float)**2)) for z in (raw, old)]
    if min(a, b) < 1.e-7 or not .5 <= b/a <= 2.:
        return None, "level"
    before = min(center-round(.0105*rate), center+min(marks)-round(.006*rate))
    after = max(center+round(.021*rate), center+max(marks)+round(.014*rate))
    if full_window:
        radius = round(rate*.033)
        before, after = min(before, center-radius), max(after, center+radius)
    if before <= 1 or after >= len(old)-1:
        return None, "guard"
    options = []
    for direction, start, end in ((True, 1, before), (False, after, len(old)-1)):
        joins = []
        for seconds in (.0048, .0032, .00255):
            trial = _join(old, raw, start, end, round(seconds*rate), direction)
            if trial is not None:
                joins.append(trial)
        if not joins:
            return None, "coherence"
        options.append(joins)
    bound = max(float(np.max(abs(np.diff(k, axis=0)))) for k in (old, raw))
    for head in options[0]:
        p, q, x, _ = head
        for tail in options[1]:
            u, v, y, _ = tail
            out = old.copy()
            out[p:q], out[q:u], out[u:v] = x, raw[q:u], y
            ratio = float(10*np.log10(max(1.e-30, np.mean(out.astype(float)**2))/b))
            slope = float(np.max(np.abs(np.diff(out, axis=0))))
            if (np.isfinite(out).all() and np.max(np.abs(out)) < 1.
                    and abs(ratio) <= 1. and slope <= 1.14*bound+.0005):
                return (out, [head, tail], ratio, slope), None
    return None, "peak_or_gain"


def _proposal(source, deck, src, dst, rate, i, marks, hit, *, reserve):
    t, u = src[i], dst[i]
    if hit["offset"] is None or "source_front" not in hit:
        return None, "unmeasured"
    phase = int(hit["source_front"]-t)
    delta = int(hit["offset"]-phase)
    if abs(delta)*4000 <= rate:
        return None, "within_250us"
    if abs(delta)*100 > rate:
        return None, "excessive_change"
    if abs(phase) > round(.010*rate):
        # The standard readback cannot retain this observation at its
        # original phase. Moving to the edge of its aperture is not valid.
        return None, "outside_readback"
    proof = _identity(source, deck, t, u, phase, hit, rate, marks)
    if proof is None:
        return None, "unverified_identity"
    return _verified_patch(source, deck, src, dst, rate, i, marks, hit, proof, reserve=reserve)


def _verified_patch(source, deck, src, dst, rate, i, marks, hit, proof, *, reserve,
                    complete_core=False):
    """Common join and preservation gates after the independent identity test."""
    t, u = src[i], dst[i]
    phase = int(hit["source_front"]-t)
    delta = int(hit["offset"]-phase)
    # Reserve the complete 33 ms observation area around every neighbour
    # and keep candidate windows disjoint even for irregular tempo maps.
    pre, post = round(.055*rate), round(.078*rate)
    radius = round(.033*rate)
    left = min(pre, t-1, u-1)
    right = min(post, len(source)-t-1, len(deck)-u-1)
    if i:
        for clock in (src, dst):
            dist = clock[i]-clock[i-1]
            left = min(left, dist-radius, int(.485*dist))
    if i+1 < len(src):
        for clock in (src, dst):
            dist = clock[i+1]-clock[i]
            right = min(right, dist-radius, int(.485*dist))
    if min(left, right) < radius:
        return None, "unsafe_spacing"
    core = sorted({0, phase, *marks})
    raw, old = source[t-left:t+right], deck[u-left:u+right]
    expanded = False
    for full in ((True,) if complete_core else (False, True)):
        result, why = _patch(raw, old, left, core, rate, full_window=full)
        if result is None and why == "coherence" and not expanded:
            # At an unrequested, unprotected neighbour we may search
            # farther for a safe join. Reserve 40 ms for any off-grid
            # contact plus its 6 ms guard on both clocks. Never let a
            # proposed group claim the space of another proposal.
            guard = round(.040*rate)+round(.006*rate)+1
            reach = round(.085*rate)
            lo, hi = left, right
            if i and i-1 not in reserve:
                limit = min(c[i]-c[i-1] for c in (src, dst))
                lo = max(lo, min(reach, limit-guard))
            if i+1 < len(src) and i+1 not in reserve:
                limit = min(c[i+1]-c[i] for c in (src, dst))
                hi = max(hi, min(reach, limit-guard))
            if (lo, hi) != (left, right):
                expanded = True
                left, right = lo, hi
                raw, old = source[t-left:t+right], deck[u-left:u+right]
                result, why = _patch(raw, old, left, core, rate, full_window=full)
        if result is None:
            if not full and why == "peak_or_gain":
                continue
            return None, why
        out, joins, gain, slope = result
        if hit["method"] == "recurring":
            # Requires the complete set of other bars in _check.
            break
        probe = measure_deck_fronts(raw, out, [left], [left], rate)[0]
        if (probe["offset"] == phase and probe.get("matched_offset") == phase
                and probe.get("correlation", 0) >= hit["correlation"]):
            break
    else:
        return None, "changed_front"
    begin, stop = joins[0][1], joins[1][0]
    if not np.array_equal(out[begin:stop], raw[begin:stop]):
        return None, "inexact_core"
    for offset in core:
        pos = left+offset
        for seconds in (.003, .005):
            size = round(rate*seconds)
            excerpt = raw[pos-size:pos+size]
            if (not np.any(excerpt) or not np.array_equal(out[pos-size:pos+size], excerpt)
                    or any(locate_preserved_attack(z, excerpt, pos, round(.012*rate)) != pos
                           for z in (raw, out))):
                return None, "ambiguous_core"
    record = dict(index=i, phase=phase, output_phase=int(hit["offset"]), shift=delta,
                  marks=list(marks), method="native_stereo", full_window=full, witnesses=proof,
                  wider_join=expanded,
                  correlation=hit["correlation"], gain_db=gain, max_step=slope,
                  source_start=t-left+begin, deck_start=u-left+begin, frames=stop-begin)
    fades = [dict(index=i, start_frame=u-left+a, end_frame=u-left+b, quality=quality)
             for a, b, _, quality in joins]
    return (u-left, out, record, fades), None


def _check(source, deck, output, src, dst, rate, original, changes):
    """Measure again on the *complete* deck. A new neighbour is not a pass."""
    check = measure_deck_fronts(source, output, src, dst, rate)
    for i, (old, new) in enumerate(zip(original, check, strict=True)):
        if i not in changes:
            if old != new:
                return None, "changed_neighbour"
            continue
        entry = changes[i]
        t, d, length = entry["source_start"], entry["deck_start"], entry["frames"]
        if not np.array_equal(source[t:t+length], output[d:d+length]):
            return None, "changed_samples"
        if (new.get("source_front") != old["source_front"] or new["method"] != old["method"]
                or new.get("support") != old.get("support")
                or new["offset"] != entry["phase"] or new.get("matched_offset") != entry["phase"]
                or new.get("correlation", 0) < old["correlation"]
                or _identity(source, output, src[i], dst[i], entry["phase"], new, rate, entry["marks"]) is None):
            return None, "changed_front"
    def power(x):
        return float(np.mean(x.astype(float)**2))

    if abs(10*np.log10(power(output)/power(deck))) > .10:
        return None, "deck_gain"
    return check, None


def review_native(source, deck, source_frames, deck_frames, rate, groups, *, protected=()):
    """Try a fresh copy from a verified dry source. Never edit either input.

    The groups and guards have the same semantics as review_transport.
    Actual sample identity is checked, including the full span of each
    group. The resulting deck is still subject to all pair/master tests.
    """
    src, dst, rate, groups, avoid = _inputs(
        source, deck, source_frames, deck_frames, rate, groups, protected)
    original = measure_deck_fronts(source, deck, src, dst, rate)
    report = dict(schema="native-transport-v1", candidate_only=True, cleared=False,
                  original=original, transferred=[], refused=[], joins=[])
    changes = {}
    output = deck.copy()
    joins = []
    reserve = set(groups) | avoid
    for i, marks in sorted(groups.items()):
        if i in avoid:
            report["refused"].append(dict(index=i, reason="protected"))
            continue
        result, reason = _proposal(source, deck, src, dst, rate, i, marks, original[i],
                                   reserve=reserve)
        if result is None:
            report["refused"].append(dict(index=i, reason=reason))
            continue
        start, patch, entry, fades = result
        output[start:start+len(patch)] = patch
        changes[i] = entry
        joins.extend(fades)
    if not changes:
        return deck, report
    measured, reason = _check(source, deck, output, src, dst, rate, original, changes)
    if measured is None:
        report["refused"].extend(dict(index=i, reason=reason) for i in changes)
        return deck, report
    report.update(transferred=list(changes.values()), verified=measured, joins=joins)
    return output, report


def review_combined(source, deck, source_frames, deck_frames, rate, groups, *, protected=()):
    """Try translations first. Recheck untouched groups on the resulting deck.

    A translation with insufficient evidence does not authorize an edit.
    A native preservation trial needs its own agreement and readback. Do
    not overwrite the decisions of the first pass, even if a different
    source excerpt would also pass. No unresolved request clears a preview.
    """
    from .attack_transport import review_transport

    src, dst, rate, groups, avoid = _inputs(
        source, deck, source_frames, deck_frames, rate, groups, protected)
    translated, first = review_transport(source, deck, src, dst, rate, groups,
                                         protected=avoid)
    kept = {p["index"] for p in first["transferred"]}
    remaining = {i: marks for i, marks in groups.items() if i not in kept}
    if not remaining:
        return translated, first
    restored, second = review_native(source, translated, src, dst, rate, remaining,
                                     protected=avoid | kept)
    if first.get("verified", first["original"]) != second["original"]:
        raise ValueError("Unrepeatable translated deck")
    changes = {row["index"] for row in second["transferred"]}
    if not changes:
        return translated, dict(first, native_refusals=second["refused"])
    # Preserve the first pass at every explicitly protected or already
    # translated contact. Include contacts well away from their slot centre.
    radius = round(rate*.010)
    safe = True
    for i, t in enumerate(dst):
        if i in changes:
            continue
        for offset in (0, *groups.get(i, ())):
            pos = t+offset
            begin, end = max(0, pos-radius), min(len(deck), pos+radius)
            if not np.array_equal(translated[begin:end], restored[begin:end]):
                safe = False
    gain = float(10*np.log10(np.mean(restored.astype(float)**2)/np.mean(deck.astype(float)**2)))
    if not safe or abs(gain) > .10:
        return translated, dict(first, native_rollback="guard" if not safe else "level")
    return restored, dict(schema="combined-transport-v1", candidate_only=True, cleared=False,
                          original=first["original"], verified=second["verified"], gain_db=gain,
                          translated_pcm_checked=True, translation_refusals=first["refused"],
                          transferred=first["transferred"]+second["transferred"],
                          refused=second["refused"], joins=first["joins"]+second["joins"])
