"""Audit an attack which fell outside one displaced correlation search.

Keep the original signed read and all refusals. Only one clipped search can
be investigated. Open the search to both sides equally. Do not recenter on
an expected answer. The thresholds and the five displaced clocks remain
identical. An independent time shift of the deck must move every estimate.
"""
from __future__ import annotations

from . import onset_review as checks
from . import onset_route as route
from .onset_sum import recheck_sum


def _record(result):
    return [[[obs["delta"], obs["probe"]["status"], obs["signed"]]
             for obs in result["observations"]], result.get("negatives", [])]


def boundary(link, old, rate):
    """Prove that a missing reading would have landed at or beyond an endpoint."""
    if link not in {"isolated", "master"}:
        raise ValueError("Check only direct measurements from the source")
    if checks.interval(link, old, rate) is not None:
        return
    observations, negatives = old
    if link == "master" and (len(negatives) != 4 or any(t is not None for _, t in negatives)):
        return
    missing = [v for v in observations if v[2] is None]
    if len(missing) != 1 or missing[0][1] != "insufficient":
        return
    delta = missing[0][0]
    if abs(delta) != round(rate*.010375):
        return
    votes = [t for _, _, span in observations if span is not None for t in span]
    if ((max(votes)-min(votes))*4000 > rate or max(map(abs, votes))*100 > rate or
            min(abs(t-delta) for t in votes) < round(.017*rate)):
        return
    return [min(votes), max(votes)]


def _common(prior, more, rate):
    if not prior or not more:
        return
    a, b = min(prior+more), max(prior+more)
    if (b-a)*4000 <= rate:
        return [a, b]


def conclude(link, original, evidence, rate):
    """Replay the decision from signed observations, including physical delays."""
    prior = boundary(link, original, rate)
    if not prior or evidence["link"] != link:
        raise ValueError("No matching boundary refusal")
    shifts = [0, -round(.004*rate), round(.004*rate), -round(.0005*rate), round(.0005*rate)]
    if link == "master":
        # The opposing-deck nulls belong to the sum, the physical shift
        # challenge belongs to the standalone deck alone.
        shifts = [0]
    records = evidence["records"]
    if [v[0] for v in records] != shifts:
        raise ValueError("Missing or repeated audio shift")
    common = prior
    for shift, observation in records:
        offset = route._integer(shift)
        item = checks.interval(link, observation, rate)
        if item is not None:
            item = [t-offset for t in item]
        common = _common(common, item, rate)
    return common


def standalone(source, deck, frame, target, rate):
    """Recompute all observations. Never authorize a timing or waveform edit."""
    old = _record(route.isolated(source, deck, frame, target, rate))
    if not boundary("isolated", old, rate):
        return
    radius = round(rate*.112)
    if min(target, len(deck)-target) < radius:
        return
    # Real unpadded samples for all shifted excerpts, including both ends
    # of each 194 ms measurement. No wrapping, crossfading or zero fill.
    evidence = dict(link="isolated", records=[])
    for seconds in (0., -.004, .004, -.0005, .0005):
        d = round(rate*seconds)
        # Move the audio by d samples while keeping the read clock fixed.
        mid = radius-abs(d)
        shifted = deck[target-d-mid:target-d+mid]
        if len(shifted) != 2*mid:
            raise ValueError("Incomplete audio for physical delay")
        result = route.isolated(source, shifted, frame, mid, rate, extended=True)
        evidence["records"].append([d, _record(result)])
    return dict(regular=old, expanded=evidence, advisory_only=True,
                span=conclude("isolated", old, evidence, rate))


def master(source, mixed, other, frame, target, rate):
    """Check all four absent-deck views in both the regular and expanded search."""
    old = _record(recheck_sum(source, mixed, other, frame, target, rate))
    if not boundary("master", old, rate):
        return
    result = recheck_sum(source, mixed, other, frame, target, rate, extended=True)
    evidence = dict(link="master", records=[[0, _record(result)]])
    return dict(regular=old, expanded=evidence, advisory_only=True,
                span=conclude("master", old, evidence, rate))


def observation(link, original, result, rate):
    """Match the regular proof before accepting supplementary evidence."""
    if result is None:
        return
    if (result["regular"] != original or result["advisory_only"] is not True
            or result["span"] != conclude(link, original, result["expanded"], rate)):
        raise ValueError("Mismatched or overstated boundary check")
    return result["span"]


def supplement(row, original, report, rate, *, pin=False):
    """Describe a second opinion separately without changing approved anchors."""
    revised = {}
    regular = checks.intervals(original, rate)
    for k, link in enumerate(("isolated", "master")):
        if report[link] is not None:
            revised[link] = observation(link, original[k], report[link], rate)
    goal = checks.shifted_target(row, pin)
    return dict(regular=route.classify(goal, regular, rate),
                supplementary=route.classify(goal, {**regular, **revised}, rate),
                spans=revised, cleared=False)
