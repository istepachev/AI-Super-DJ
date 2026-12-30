"""Advisory reciprocal confirmation in a sum, with four missing-source controls.

The isolated reading selects what to examine. Neither its delay, nor a
previous verdict or nominal phase enters the search for the mixed signal.
"""
from __future__ import annotations

from . import attack_readback as rb, onset_reciprocal as search, onset_review as checks
from . import onset_route as route, onset_sum


def _evidence(x, mixed, n, rate):
    probe = search.measure(x, mixed, n, n, rate)
    return dict(observed=probe, spectral=search._independent(x, mixed, n, n, rate))


def examine(source, deck, other, master, frame, target, rate):
    """Repeat the search regardless of the known mix delays; never use the other as a reference."""
    search._sample_rate(rate)
    if len(other) != len(master) or len(deck) != len(master):
        raise ValueError("Check identical output lengths")
    n = round(rate*.112)
    x = rb._extract(source, frame, n)
    own, rival, total = [rb._extract(signal, target, n) for signal in (deck, other, master)]
    if any(v is None for v in (x, own, rival, total)):
        raise ValueError("Incomplete reciprocal interval")
    absent = []
    for z in onset_sum._negative_views(rival, rate):
        seen = search._read(search._views(x, z, n, n, rate), 0, rate)
        absent.append([seen, search._independent(x, z, n, n, rate)])
    # Fit only the OTHER deck on the flanks, excluding the central 70 ms.
    fitted = [[params, _evidence(x, rest, n, rate)]
              for params, rest in rb._fit(total, rival, rate)]
    return dict(dry=search.measure(x, own, n, n, rate), direct=_evidence(x, total, n, rate),
                fitted=fitted, absent=absent)


def _votes(proof, rate):
    """Never hide a competing peak from an incomplete search."""
    report = proof["observed"]
    if report["rate"] != rate:
        raise ValueError("Changed mixed clock")
    outcome = search.conclude(report)
    votes = list(map(route._integer, proof["spectral"]))
    for movement, trial in report["trials"]:
        if trial["status"] == "insufficient":
            votes.extend(route._integer(t)-movement for t in trial["central"]["votes"])
            continue
        votes.extend(route._integer(t)-movement for t in trial["independent"])
        for _, one, two in trial["readings"]:
            votes.extend(route._integer(t)-movement for t in one["votes"])
            votes.extend(trial["candidate"]-route._integer(t)-movement for t in two["votes"])
    return outcome, votes


def assess(row, original, proof, rate, pin=False):
    """Report only a supplementary observation. Preserve the original decision."""
    prior = checks.intervals(original, rate)
    dry = search.compare(original[0], proof["dry"], rate)
    if dry["status"] not in {"additional", "search_boundary"}:
        return dict(status="ineligible")
    absent, fitted = proof["absent"], proof["fitted"]
    if len(absent) != 4 or [len(p) for p, _ in fitted] not in ([], [1], [1, 2]):
        raise ValueError("Missing opponent or invalid gain models")
    for seen, signed in absent:
        if search._supported(seen) or seen["votes"] or signed:
            return dict(status="opponent_response")
    if prior["transfer"] is None:
        return dict(status="no_transfer")
    old, nulls = original[1]
    if (len(nulls) != 4 or any(value is not None for _, value in nulls)
            or any(kind in {"edge", "indistinguishable", "conflict"} for _, kind, _ in old)):
        return dict(status="previous_objection")
    times = [t for _, _, pair in old if pair is not None for t in pair]
    reliable, accepted = [], []
    for view in [proof["direct"], *(sample for _, sample in fitted)]:
        found, votes = _votes(view, rate)
        if found["status"] in {"ambiguous", "inconsistent"}:
            return dict(status="ambiguous")
        reliable.append(found["status"] == "corroborated")
        if reliable[-1]:
            accepted.extend(found["samples"])
        times.extend(votes)
    if not reliable[0] and not (len(reliable) == 3 and all(reliable[1:])):
        return dict(status="unconfirmed")
    if not search._limits(times+accepted+dry["samples"], rate):
        return dict(status="competing")
    spans = dict(isolated=dry["samples"], master=[min(times+accepted), max(times+accepted)],
                 transfer=prior["transfer"])
    target = checks.shifted_target(row, pin)
    return dict(status=dry["status"], direct=reliable[0], fitted=reliable[1:], signed=spans,
                relative_to_plan=route.classify(target, spans, rate))
