"""Replay the source-only review order on three historical programmes.

An expanded queue touches more positions. Report both the original first
quarter and the original model extended to exactly the same per-side budget.
Failures are revealed only after the order is frozen. Unique rows are keyed
by the historical context digest (source conditions and outcome), not by
a song title. The three historical cohorts are not a prospective trial.
"""
from __future__ import annotations

from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from superdj.attack_priority import inspection_stages
from superdj.pulse_risk import _profile, _score


DIGEST = "e3b9f708f1be0fae56886a519f01db90608714c89554142c3d5daf327e9fa53e"
STAGES = ("first", "required", "offset", "extended", "jumps", "stamped", "remaining")


def read_history():
    path = Path(__file__).with_name("pulse-priority-v1.json.gz")
    data = gzip.decompress(path.read_bytes())
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Changed pre-stretch test fixture")
    return json.loads(data)


def rank(points):
    model = _profile()
    loss = _score(points, model["loss"])
    drift = _score(points, model["timing"])
    priorities = np.logaddexp(drift, np.log(model["loss_weight"])+loss)
    old = (np.argsort(-priorities, kind="stable")+1).tolist()
    results = inspection_stages(points, old)
    if (not results["all_beats_required"] or not results["advisory_only"]
            or results["output_measured"] or tuple(results["stages"]) != STAGES
            or sorted(results["order"]) != list(range(1, len(points)+1))):
        raise ValueError("Incomplete inspection order")
    return old, results["stages"]


def _score_queue(counts, flags, order):
    values = [flags[i-1] for i in order]
    counts["positions"] += len(order)
    for name, mask in (("affected", 3), ("missing", 1), ("late", 2)):
        n = sum(bool(v & mask) for v in values)
        counts[name] += n
        counts[name+"_sides"] += int(n > 0)


def assess(items, rankings, *, distinct):
    used = {}
    stages = {name: Counter() for name in STAGES}
    same_cost = {name: Counter() for name in STAGES}
    for item in items:
        old, blocks = rankings[item["signal"]]
        flags = item["flags"]
        if (len(flags) != len(old) or item["first"] != blocks["first"] or
                any(type(x) is not int or x not in range(4) for x in flags)):
            raise ValueError("Changed baseline or outcome dimension")
        key = item["context"]
        if distinct and key in used:
            if used[key] != item:
                raise ValueError("Duplicate key with different measurements")
            continue
        used[key] = item
        order = []
        for name, cells in blocks.items():
            order.extend(cells)
            _score_queue(stages[name], flags, order)
            _score_queue(same_cost[name], flags, old[:len(order)])
    return dict(sides=len(used) if distinct else len(items), stages=stages,
                earlier_model_at_equal_cost=same_cost)


def benchmark(data):
    fields = data["fields"]
    # No flags, receipt IDs, group, file identity, position in the playlist,
    # or other attempts from the same track are passed into the ranking.
    orders = [rank([dict(zip(fields, row, strict=True)) for row in samples])
              for samples in data["signals"]]
    groups = []
    for group, info in enumerate(data["groups"]):
        items = [q for q in data["attempts"] if q["group"] == group]
        if len(items) != info["sides"]:
            raise ValueError("Missing or repeated source cohort")
        groups.append(dict(**info, all=assess(items, orders, distinct=False),
                           unique=assess(items, orders, distinct=True)))
    if sum(g["sides"] for g in groups) != len(data["attempts"]):
        raise ValueError("Unassigned cohort")
    totals = [q["unique"] for q in groups]
    merged = {}
    for method in ("stages", "earlier_model_at_equal_cost"):
        merged[method] = {k: dict(sum((q[method][k] for q in totals), Counter())) for k in STAGES}
    return dict(groups=groups, unique=sum(q["sides"] for q in totals), **merged)


if __name__ == "__main__":
    print(json.dumps(benchmark(read_history()), sort_keys=True))
