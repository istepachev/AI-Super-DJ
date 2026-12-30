"""Cross-check a recurring rhythm before borrowing timing from another bar.

A different beat can have precisely the same texture without the same
drum onset. Compare each direct measurement with paths through a third
bar. Never assign an instrument or change a guide from these differences.
"""
from __future__ import annotations

from collections import Counter
import math


def _check(ok):
    if not ok:
        raise ValueError("Inconsistent recurring phase evidence")


def _close(values, rate):
    return (max(values)-min(values))*4000 <= rate


def _valid_lags(times, n, rate):
    return (isinstance(times, list) and len(times) == n
            and all(type(t) is int and abs(t) < round(.067*rate) for t in times)
            and _close(times, rate))


def _search(data, n, rate):
    if data is None and n == 2:
        return []
    _check(isinstance(data, dict) and _valid_lags(data["lags"], n, rate))
    for key, threshold in (("min_z", 5.), ("min_gap_sigma", 1.2), ("min_peak", .02)):
        value = data[key]
        _check(type(value) in (float, int) and math.isfinite(value) and value >= threshold)
    return data["lags"]


def _proof(record, rate):
    centre = _search(record["centre"], 6, rate)
    left = _search(record["before"], 2, rate)
    right = _search(record["after"], 2, rate)
    ctrl = record["controls"]
    trials = [(side, round(rate*d)) for side in (-1, 1)
              for d in (-.017, .017, -.0005, .0005)]
    observed, rejected = centre[:], []
    for expected, (side, delta, replies) in zip(trials, ctrl["displaced"], strict=True):
        _check(type(side) is int and type(delta) is int and (side, delta) == expected
               and (replies == [] or _valid_lags(replies, 6, rate)))
        if not replies or any(abs(q-p)*4000 <= rate for p in centre for q in replies):
            rejected.append([side, delta])
        observed.extend(t-side*delta for t in replies)
    _check(ctrl["failed_shifts"] == rejected and ctrl["bounds"] == [min(observed), max(observed)])
    for key in ("reversed_match", "surrogate_match"):
        _check(type(ctrl[key]) is bool)
    ok = not (rejected or ctrl["reversed_match"] or ctrl["surrogate_match"]) and _close(observed, rate)
    _check(ctrl["passed"] is ok)
    conflict = not _close(centre+left+right, rate)
    status = ("conflict" if conflict else "not_repeated" if not ok
              else "continuous" if left and right else "local")
    lag = sorted(centre)[3] if ok and not conflict else None
    _check(record["status"] == status and type(record["lag"]) is type(lag) and record["lag"] == lag)
    if lag is None or not _close(observed+left+right, rate):
        return
    times = observed+left+right
    return min(times), max(times)


def _paths(graph, i, j, meter):
    """The witness must be in a third bar. No path may introduce a new link."""
    direct = graph[i][j]
    result = []
    for k in sorted(graph[i].keys() & graph[j].keys()):
        if len({v//meter for v in (i, j, k)}) != 3:
            continue
        a, b = graph[i][k], graph[k][j]
        result.append([k, a[0]+b[0], a[1]+b[1]])
    lows = [direct[0], *(v[1] for v in result)]
    highs = [direct[1], *(v[2] for v in result)]
    return [min(lows), max(highs)], result


def compare(guides, offsets, report, rate, meter):
    """Leave the current position out, including when its time is known.

    'offsets' are independently established drum times relative to each
    guide, or None. Every competing qualified donor contributes to the
    uncertainty range, including those lacking a third-bar cross-check.
    """
    _check(type(rate) is int and 16000 <= rate <= 192000 and type(meter) is int and meter in (3, 4)
           and len(guides) == len(offsets) >= 2 and all(type(t) is int and t >= 0 for t in guides)
           and all(b > a for a, b in zip(guides, guides[1:]))
           and all(t is None or type(t) is int for t in offsets))
    _check(report["advisory_only"] is True and report["verified_controls"] is True)
    edges = Counter()
    graph = [{} for _ in guides]
    last = (-1, -1)
    for record in report["links"]:
        i, j = record["first"], record["second"]
        _check(type(i) is int and type(j) is int and 0 <= i < j < len(graph)
               and (i, j) > last and j-i <= 8*meter and not (j-i) % (2 if meter == 4 else 3)
               and record["guide_gap"] == guides[j]-guides[i])
        last = i, j
        proof = _proof(record, rate)
        edges[record["status"]] += 1
        if proof is not None:
            graph[i][j] = proof
            graph[j][i] = -proof[1], -proof[0]
            edges["full_span"] += 1
    _check(type(report["examined"]) is int and report["examined"] >= len(report["links"]))
    edges["examined"] = report["examined"]
    rows = []
    for i, adjacent in enumerate(graph):
        witnesses, donors, bad = [], [], []
        for j in sorted(adjacent):
            span, paths = _paths(graph, i, j, meter)
            if paths:
                if _close(span, rate):
                    witnesses.append(j)
                else:
                    bad.append(j)
            if offsets[j] is not None:
                # The measured lag is timing at j minus timing at i.
                donors.append([j, offsets[j]-span[1], offsets[j]-span[0]])
        reliable = [d[0] for d in donors if d[0] in witnesses]
        independent = len({j//meter for j in reliable if j//meter != i//meter})
        bounds = [min(d[1] for d in donors), max(d[2] for d in donors)] if donors else None
        if not bounds:
            status = "no_donor"
        elif not _close(bounds, rate):
            status = "conflicting_donors"
        elif bad:
            status = "inconsistent_paths"
        elif independent < 2:
            status = "insufficient_bars"
        else:
            status = "relative_only"
        rows.append(dict(index=i, status=status, bounds=bounds, direct=len(adjacent),
                         closed=witnesses, conflict=bad, donors=donors, other_bars=independent))
    return dict(rows=rows, edges=edges, advisory_only=True, playback_changed=False, cleared=False)
