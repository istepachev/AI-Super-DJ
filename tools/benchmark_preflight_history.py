"""Replay a source-only warning queue on 325 historic transition attempts.

The rows contain no audio. The integer lags were measured at 8 kHz in
isolated, half and equal competitor trials. The controls include identical
pairs with different rendered outcomes. Evaluate the queue once per
geometry, then unseal the outcome and count both attempts and geometries.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path

from superdj.attack_competition import bass_stress, inspection_priority
from superdj.pulse_blend_preview import _rank
from superdj.pulse_preview import coverage_hint

SOURCE = Path(__file__).with_name("preflight-stress-v1.json.gz")
DIGEST = "13c239655580cc72facf53165178597cfd6d0bf52060542562ecd373e6bc5f25"


def read_history():
    raw = gzip.decompress(SOURCE.read_bytes())
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Changed source stress history")
    return json.loads(raw)


def _observe(side, beats):
    active = side["active"]
    if (active != sorted(set(active)) or any(not 1 <= i < beats for i in active)
            or len(side["values"]) != 3):
        raise ValueError("Invalid source stress positions")
    # Keep the third historical passband for future comparisons. This
    # version uses the original body test and the distinct bass test.
    body, bass, _ = [dict(zip(active, values, strict=True)) for values in side["values"]]
    native = [p for p in body.values() if p[0] is not None]

    def count(k):
        return sum(p[k] is not None and abs(p[k]) <= 24 for p in native)

    late = sum(p[2] is not None and abs(p[2]) > 24 for p in native)
    return dict(signal=_rank(len(active), len(native), count(1), count(2), late)), bass


def forecast(pair):
    n = pair["beats"]
    coverage = [coverage_hint(n, *row) for row in pair["coverage"]]
    (tail, x), (head, y) = [_observe(side, n) for side in pair["stress"]]
    gaps = pair.get("bass_bins", [])
    if len(gaps) not in (0, 6):
        raise ValueError("Incomplete six-way energy profile")
    return inspection_priority(coverage, dict(tail=tail, head=head), bass_stress(x, y),
                               bass_gap=any(count >= 4 for count in gaps))


def benchmark(record=None):
    if record is None:
        record = read_history()
    if record["schema"] != "preflight-stress-v1":
        raise ValueError("Wrong source stress history")
    forecasts = {k: forecast(pair) for k, pair in record["pairs"].items()}
    cases = record["cases"]
    by_geometry, by_group, sources = defaultdict(set), defaultdict(Counter), defaultdict(set)
    unique = defaultdict(set)
    for k, fold, outcome in cases:
        tag = "accepted" if outcome in ("pass", "accepted") else "refused"
        by_geometry[k].add(tag)
        sources[fold].update(record["pairs"][k]["sources"])
        queue = forecasts[k]["queue"]
        for cohort in (tag, "cause_" + outcome):
            key = fold + "/" + cohort
            by_group[key].update({"attempts": 1, queue: 1})
            unique[key].add(k)
    if set(by_geometry) != set(forecasts):
        raise ValueError("Unreferenced source measurements")
    if sources["hold"] & (sources["dev"] | sources["late"] | sources["ladder"]):
        raise ValueError("Repeated recording in source comparison")
    return dict(schema="stress-queue-history-v1", source_only=True,
                attempts=len(cases), geometries=len(forecasts),
                mixed_outcomes=sum(len(tags) > 1 for tags in by_geometry.values()),
                cohorts={key: dict(counts, geometries=len(unique[key]),
                                   review=counts["first"] + counts["second"])
                         for key, counts in sorted(by_group.items())})


if __name__ == "__main__":
    print(json.dumps(benchmark(), allow_nan=False, sort_keys=True))
