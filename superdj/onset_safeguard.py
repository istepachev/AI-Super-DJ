"""Veto paired timing regressions before mixing and again after mastering.

The source clocks and declared locks are common inputs, never two estimates
chosen from competing renders. A missing measurement cannot improve a result.
Independent links are checked even when an end-to-end verdict is unavailable.
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction

from . import onset_dry as dry
from . import onset_review as checks
from . import onset_route as route


def _change(before, after, rate):
    """Compare worst endpoints with integer sample thresholds."""
    if before is None:
        return "new" if after is not None else "unknown"
    if after is None:
        return "lost"
    a, b = max(map(abs, before)), max(map(abs, after))
    for scale, count in ((4000, 1), (1000, 3)):
        if a*scale <= count*rate < b*scale:
            return "regressed"
        if b*scale <= count*rate < a*scale:
            return "improved"
    if a*1000 > 3*rate and (b-a)*4000 > rate:
        return "increased_outlier"
    return "retained"


def _errors(item):
    values = item.get("error_samples")
    return None if values is None else tuple(Fraction(*z) for z in values)


def _record(stats, failures, key, slot, before, after, rate):
    status = _change(before, after, rate)
    stats.setdefault(key, Counter())[status] += 1
    if status in {"lost", "regressed", "increased_outlier"}:
        failures.append(dict(link=key, slot=slot, reason=status,
                             before=checks._encode(*before),
                             after=None if after is None else checks._encode(*after)))


def _path(item):
    if item["verdict"] not in {"within_250us", "within_3ms", "over_3ms"}:
        return None
    values = _errors(item["isolated"])+_errors(item["master"])
    return min(values), max(values)


def _compare_pairs(stats, failures, key, before, after, rate):
    for old, new in zip(before, after, strict=True):
        if old["slot"] != new["slot"]:
            raise ValueError("Opposing drum contacts changed")
        _record(stats, failures, key, old["slot"], _errors(old), _errors(new), rate)


def _freeze(clock, rate):
    if set(clock) != {"a", "b"}:
        raise ValueError("Expected both clocks")
    rows, pins = {}, {}
    for key in "ab":
        spec = clock[key]
        if route._integer(spec["rate"]) != rate:
            raise ValueError("Mismatched rates")
        rows[key] = route.clock(spec["cells"], spec["source_frames"], spec["output_frames"])
        pins[key] = [route._integer(i) for i in spec["pins"]]
    if list(clock["a"]["output_frames"]) != list(clock["b"]["output_frames"]):
        raise ValueError("Mismatched paired timeline")
    return rows, pins


def review(clock, before, after, *, mastered):
    """Rebuild the two dry pairs or both three-link measurements from raw trials.

    Pass isolated records for dry review and the full signed measurements
    for post-master review. Before and after use the same source observations.
    A clean comparison is only a non-regression check. It cannot certify
    every original hit or clear an export.
    """
    if any(set(data) != {"a", "b"} for data in (clock, before, after)) or type(mastered) is not bool:
        raise ValueError("Select one comparison stage for two complete decks")
    rate = route._integer(clock["a"]["rate"])
    rows, pins = _freeze(clock, rate)
    stats, failures, snapshots = {}, [], []
    for data in (before, after):
        decks, paths = {}, {}
        for key in "ab":
            dry_records = data[key]
            if mastered:
                paths[key] = [checks.describe(row, proof, rate, row["slot"] in pins[key])
                              for row, proof in zip(rows[key], data[key], strict=True)]
                dry_records = [w[0] if w is not None else None for w in data[key]]
            decks[key] = dry.positions(rows[key], dry_records, pins[key], rate)
        snapshots.append((decks, paths))
    (old, prev), (new, curr) = snapshots
    for side in "ab":
        for i, row in enumerate(rows[side]):
            if row["status"] != "measured":
                continue
            _record(stats, failures, side+".isolated", i, _errors(old[side][i]),
                    _errors(new[side][i]), rate)
            if mastered:
                a, b = prev[side][i], curr[side][i]
                _record(stats, failures, side+".master", i,
                        _errors(a["master"]), _errors(b["master"]), rate)
                _record(stats, failures, side+".transfer", i, a["signed"]["transfer"],
                        b["signed"]["transfer"], rate)
                _record(stats, failures, side+".path", i, _path(a), _path(b), rate)
    _compare_pairs(stats, failures, "pair.isolated",
                   dry._pairs(old["a"], old["b"], rate), dry._pairs(new["a"], new["b"], rate), rate)
    if mastered:
        _compare_pairs(stats, failures, "pair.master", checks.compare(prev["a"], prev["b"], rate),
                       checks.compare(curr["a"], curr["b"], rate), rate)
    return dict(schema="paired-safeguard-v1", rate=rate, master_checked=mastered,
                advisory_only=True, cleared=False, playback_changed=False,
                regressions=failures, counts={k: dict(v) for k, v in stats.items()})
