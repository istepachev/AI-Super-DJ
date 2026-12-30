"""Audit integer stereo transfers inside a rendered, unmastered deck.

The measured error is rendered phase minus source phase. It is not the
distance to a musical grid. Keep intentional offbeats, both channels and
close attacks together. The original deck, all protected groups and the
source timing are immutable. Resulting audio is a candidate: the complete
two-deck and master checks remain mandatory before delivery.
"""
from __future__ import annotations

from numbers import Integral

import numpy as np
from scipy.signal import correlate

from .sample_locked_deck import locate_preserved_attack, lock_attack_samples
from .source_deck_fronts import measure_deck_fronts


def _integer(i):
    if not isinstance(i, Integral) or isinstance(i, bool):
        raise ValueError("Expected integer samples")
    return int(i)


def _windows(source, output, start, target, rate):
    """Match two lengths, with and without differentiation, in stereo."""
    radius = round(.0118*rate)
    out = []
    for left, right in ((.0024, .0051), (.0045, .0086)):
        a, b = round(rate*left), round(rate*right)
        if (start < a or start+b > len(source) or target < radius+a
                or target+b+radius > len(output)):
            return []
        for order in (0, 1):
            ref = np.diff(source[start-a:start+b].astype(float), n=order, axis=0)
            span = np.diff(output[target-a-radius:target+b+radius].astype(float),
                           n=order, axis=0)
            ref -= np.mean(ref, axis=0)
            power = float(np.sum(ref**2))
            if power < 1.e-6:
                return []
            n = len(ref)
            sums = np.vstack((np.zeros((1, 2)), np.cumsum(span, axis=0)))
            sq = np.r_[0., np.cumsum(np.sum(span**2, axis=1))]
            energy = sq[n:]-sq[:-n]-np.sum((sums[n:]-sums[:-n])**2, axis=1)/n
            dot = sum(correlate(x, y, mode="valid", method="fft")
                      for x, y in zip(span.T, ref.T))
            score = dot/np.sqrt(np.maximum(1.e-15, energy*power))
            i = int(np.argmax(score))
            other = abs(np.arange(len(score))-i) > round(rate*.0014)
            if i in (0, len(score)-1) or not np.isfinite(score).all():
                return []
            out.append(dict(shift=i-radius, score=float(score[i]), samples=n,
                            order=order, gap=float(score[i]-np.max(score[other]))))
    return out


def _evidence(source, deck, src, dst, rate, marks, hit, *, residual=None):
    """Return no decision on a second distinct clock or an ambiguous peak."""
    phase = int(hit["source_front"]-src)
    delay = int(hit["offset"]-phase)
    if ("matched_offset" not in hit or "competing_offset" in hit or abs(phase) > .010*rate
            or hit["method"] not in ("bright", "recurring", "recurring_after_precursor")):
        return
    if residual is not None and (delay != residual or abs(delay)*4000 > rate):
        return
    pairs = []
    for offset in dict.fromkeys((0, phase, *marks)):
        probes = _windows(source, deck, src+offset, dst+offset, rate)
        if len(probes) != 4:
            return
        if any(v["score"] >= .55 and v["gap"] >= .15 and
               abs(v["shift"]-delay)*4000 > rate for v in probes):
            return
        pairs.append(dict(offset=offset, views=probes))
    main = [v for p in pairs if p["offset"] in (0, phase) for v in p["views"]]
    deriv = [v for v in main if v["order"] == 1]

    def votes(views, strength, gap):
        shifts = [delay, int(hit["matched_offset"])-phase, *[v["shift"] for v in views]]
        return (all(v["score"] >= strength and v["gap"] >= gap for v in views)
                and (max(shifts)-min(shifts))*4000 <= rate)

    # A bass line below a well-marked hat can obscure the unfiltered
    # correlation. Test the bright edge separately. Weak or competing
    # derivative support then requires *all* full-band windows to agree.
    if hit["correlation"] >= .72 and votes(deriv, .78, .20):
        method = "bright_and_derivatives"
    elif (hit["method"] == "bright" and len(main) == 8
          and votes(main, .55, .25) and max(v["score"] for v in main) >= .72):
        method = "unanimous_stereo"
    else:
        return
    return dict(phase=phase, output_phase=int(hit["offset"]), shift=delay,
                method=method, witnesses=pairs, correlation=hit["correlation"])


def _quality(audio, segment, start, a, b):
    stop = start+len(segment)
    p, q = audio[start+a:stop+a], audio[start+b:stop+b]
    low, high = sorted(float(np.mean(s.astype(float)**2)) for s in (p, q))
    mean = float(np.mean(segment.astype(float)**2))
    changes = [float(np.max(abs(np.diff(s, axis=0)))) for s in (p, q, segment)]
    ok = bool((low <= 1.e-5 or .49*low <= mean <= 2*high)
              and changes[-1] <= 1.14*max(changes[:2])+.0005)
    return dict(passed=ok, before=[low, high], after=mean, steps=changes)


def _alternative(audio, start, end, rate, width, left, right):
    """Try another join *within* the original guard boundaries.

    Rank the same-length blends by waveform distance and energy. Require
    extra headroom on a retry. The two protected ends do not move.
    """
    half = width//2
    gap = min(end-start, (end+right)-(start+left))
    guard = min(round(.040*rate), gap//2-half)
    mid = (start+end)//2
    lo = max(start+guard, mid-round(.075*rate)-half, -min(left, right))
    hi = min(end-guard-width, mid+round(.075*rate)-half,
             len(audio)-width-max(left, right))
    if hi < lo:
        return
    p = audio[lo+left:hi+left+width].astype(float)
    q = audio[lo+right:hi+right+width].astype(float)
    # A retry cannot trade a local cancellation for a louder discontinuity.
    diff = np.mean((p-q)**2 + .03*(p*p+q*q), axis=1)
    cs = np.r_[0., np.cumsum(diff)]
    ramp = .5-.5*np.cos(np.linspace(0., np.pi, width))
    # Screen every legal centre at once. These correlations only rank retries.
    # Recheck the real rounded output below, including its sample derivative.
    def energy(x, y, window):
        return correlate(np.mean(x*y, axis=1), window, mode="valid", method="auto")/width

    one = np.ones_like(ramp)
    first, second = energy(p, p, one), energy(q, q, one)
    blended = (energy(p, p, (1-ramp)**2)+energy(q, q, ramp**2)
               + 2*energy(p, q, ramp*(1-ramp)))
    viable = np.flatnonzero((blended >= .75*np.minimum(first, second))
                            & (blended <= 1.5*np.maximum(first, second)))
    order = viable[np.argsort((cs[width:]-cs[:-width])[viable], kind="stable")]
    ramp = ramp[:, None]
    for k in order:
        index = lo+int(k)
        blend = (p[k:k+width]*(1-ramp)+q[k:k+width]*ramp).astype(audio.dtype)
        evidence = _quality(audio, blend, index, left, right)
        low, high = evidence["before"]
        if (evidence["passed"] and .75*low <= evidence["after"] <= 1.5*high):
            return index, blend, evidence


def _blend(deck, rate, anchors):
    out, joins = lock_attack_samples(deck, rate, anchors, maximum_shift_seconds=.010)
    controls = [(0, 0), *anchors, (len(deck)-1, len(deck)-1)]
    regions = [(l, r, a-l, b-r) for (a, l), (b, r) in zip(controls, controls[1:])
               if a-l != b-r]
    for (l, r, a, b), join in zip(regions, joins, strict=True):
        p, q = join["start_frame"], join["end_frame"]
        if not (l <= p < q <= r and join["left_offset_frames"] == a
                and join["right_offset_frames"] == b):
            raise RuntimeError("Unexpected stereo join")
        test = _quality(deck, out[p:q], p, a, b)
        if not test["passed"]:
            alternative = _alternative(deck, l, r, rate, q-p, a, b)
            if alternative is None:
                return None, []
            at, segment, accepted = alternative
            end = at+len(segment)
            # Restore the old blend in full, including a possible overlap.
            begin, stop = min(p, at), max(q, end)
            out[begin:at] = deck[begin+a:at+a]
            out[at:end] = segment
            out[end:stop] = deck[end+b:stop+b]
            join.update(previous=dict(start=p, end=q, quality=test), start_frame=at,
                        end_frame=end, quality=accepted)
        else:
            join.update(quality=test)
    return out, joins


def _anchors(clock, rate, changes, groups):
    points = [(p+changes.get(i, 0), p) for i, p in enumerate(clock)]
    for i, shift in changes.items():
        marks = (0, *groups[i])
        for offset in {min(marks), max(marks)}:
            if abs(offset) >= round(.026*rate):
                target = clock[i]+offset
                points.append((target+shift, target))
    points.sort(key=lambda t: t[1])
    if any(min(c-a, d-b) < round(.025*rate) for (a, b), (c, d) in zip(points, points[1:])):
        return []
    return points


def _check_transfer(before, after, rate, clock, changes, groups, observations):
    """Prove sample-for-sample identity in both channels around each mark."""
    edge = round(.004*rate)
    if (after is None or after.shape != before.shape or not np.isfinite(after).all()
            or np.max(np.abs(after)) >= 1.
            or not np.array_equal(after[:edge], before[:edge])
            or not np.array_equal(after[-edge:], before[-edge:])):
        return False
    for i, dst in enumerate(clock):
        movement = changes.get(i, 0)
        obs = observations[i]
        offsets = set((0, *groups.get(i, ())))
        if obs["offset"] is not None:
            offsets.add(obs["offset"]-movement)
        for offset in offsets:
            k = dst+offset
            for window in (.003, .005):
                r = round(window*rate)
                t = k+movement
                if min(k, t) < r or max(k, t)+r > len(after):
                    return False
                excerpt = before[t-r:t+r]
                if not np.array_equal(after[k-r:k+r], excerpt):
                    return False
                if movement and locate_preserved_attack(
                        after, excerpt, k, round(.012*rate)) != k:
                    return False
    return True


def _attempt(source, deck, src, dst, rate, groups, baseline, wanted):
    changes = {i: event["shift"] for i, event in wanted.items()}
    protected = {i: (*groups.get(i, ()), wanted[i]["phase"])
                 if i in wanted else groups.get(i, ()) for i in range(len(src))}
    points = _anchors(dst, rate, changes, protected)
    if (not points or min(points[0]) < round(.012*rate)
            or max(points[-1])+round(.012*rate) >= len(deck)):
        return None, "unsafe_spacing"
    altered, joins = _blend(deck, rate, points)
    if altered is None:
        return None, "unsafe_join"
    if not _check_transfer(deck, altered, rate, dst, changes, protected, baseline):
        return None, "unverified_samples"
    check = measure_deck_fronts(source, altered, src, dst, rate)
    for i, (old, new) in enumerate(zip(baseline, check, strict=True)):
        if old.get("offset") is None:
            if new.get("offset") is not None:
                return None, "new_unrelated_front"
            continue
        if (new.get("source_front") != old["source_front"]
                or new.get("offset") != old["offset"]-changes.get(i, 0)
                or old.get("method") != new.get("method")):
            return None, "changed_neighbour"
        if i not in changes:
            continue
        if new.get("correlation", -1)+.002 < old["correlation"]:
            return None, "weaker_match"
        evidence = _evidence(source, altered, src[i], dst[i], rate,
                             groups[i], new, residual=0)
        if not evidence:
            return None, "unconfirmed_transfer"
    return (altered, joins, check), None


def _inputs(source, deck, source_frames, deck_frames, rate, groups, protected):
    rate = _integer(rate)
    if rate < 16000 or rate > 192000:
        raise ValueError("Invalid sample rate")
    src, dst = [[_integer(v) for v in clock] for clock in (source_frames, deck_frames)]
    if not src or len(src) != len(dst):
        raise ValueError("Expected paired interior clocks")
    for samples, positions in ((source, src), (deck, dst)):
        if (samples.ndim != 2 or samples.shape[1] != 2 or samples.dtype.kind != "f"
                or any(b-a < .060*rate for a, b in zip(positions, positions[1:]))
                or positions[0] < 0 or positions[-1] >= len(samples)):
            raise ValueError("Use increasing stereo subdivision clocks")
    if (np.shares_memory(source, deck) or not np.isfinite(source).all()
            or not np.isfinite(deck).all()
            or np.max(np.abs(deck)) >= 1.):
        raise ValueError("Expected separate source and rendered samples")
    avoid = {_integer(i) for i in protected}
    groups = {_integer(i): tuple(sorted({_integer(v) for v in values}))
              for i, values in groups.items()}
    if not (set(groups) | avoid) <= set(range(len(src))):
        raise ValueError("Invalid group index")
    if any(not m or max(map(abs, m)) > round(.040*rate) for m in groups.values()):
        raise ValueError("Missing or outlying source contacts")
    return src, dst, rate, groups, avoid


def review_transport(source, deck, source_frames, deck_frames, rate, groups, *, protected=()):
    """Propose a checked transfer of selected groups on one stereo deck.

    The paired clocks contain interior subdivision centres only. Keys in
    groups are zero-based indices into both clocks. Values are all known
    simultaneous or nearby contacts as *signed source offsets*, in samples.
    Omitted cells are guarded, never requested. Pass protected indices for
    manual timing, clipping, competing decisions or previously locked groups.
    No successful transfer grants final mix approval.
    """
    src, dst, rate, groups, avoid = _inputs(
        source, deck, source_frames, deck_frames, rate, groups, protected)
    baseline = measure_deck_fronts(source, deck, src, dst, rate)
    report = dict(schema="stereo-transport-v1", candidate_only=True, cleared=False,
                  original=baseline, transferred=[], refused=[], joins=[])
    requests = {}

    def refuse(i, why):
        report["refused"].append(dict(index=i, reason=why))

    for i, marks in sorted(groups.items()):
        row = baseline[i]
        if i in avoid:
            refuse(i, "protected")
        elif row["offset"] is None or "matched_offset" not in row:
            refuse(i, "unmeasured")
        else:
            shift = row["offset"]-(row["source_front"]-src[i])
            if abs(shift)*4000 <= rate:
                refuse(i, "within_250us")
            elif abs(shift)*100 > rate:
                refuse(i, "excessive_change")
            else:
                proof = _evidence(source, deck, src[i], dst[i], rate, marks, row)
                if proof:
                    requests[i] = proof
                else:
                    refuse(i, "conflicting_or_weak")
    if not requests:
        return deck, report
    result, why = _attempt(source, deck, src, dst, rate, groups, baseline, requests)
    # A failed block does not license a partial or unverified change. Retry
    # only a bounded set. Always restart on the *original* rendered deck.
    if not result and 1 < len(requests) <= 16:
        chosen = {}
        for i, item in requests.items():
            trial = {**chosen, i: item}
            tested, reason = _attempt(source, deck, src, dst, rate, groups, baseline, trial)
            if tested:
                result, chosen = tested, trial
            else:
                refuse(i, reason)
        requests = chosen
    if not result:
        for i in requests:
            refuse(i, why)
        return deck, report
    output, changes, check = result
    report.update(joins=changes, verified=check, transferred=[
        dict(index=i, marks=list(groups[i]), **v) for i, v in requests.items()])
    return output, report
