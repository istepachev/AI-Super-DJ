"""Replay the second search for endpoint losses, preserving the original score."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

from superdj import onset_horizon as horizon
from tools import benchmark_subdivision_path as baseline


DIGEST = "c8361427cf0f0ecd901c0117a16e8937963d951681681ba79a18cc0c1332a8ec"


def reference():
    file = Path(__file__).with_name("pulse-search-boundary-v1.json.gz")
    data = gzip.decompress(file.read_bytes())
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Changed boundary bank")
    return json.loads(data)


def score(source, evidence, *, detail=False):
    if evidence["base"] != baseline.PROOF:
        raise ValueError("Mismatched master and source bank")
    reports = iter(evidence["rows"])
    outcomes, cases, total = Counter(), [], Counter()
    for n, plans, records in baseline.plans(source):
        for side in "ab":
            meta, events, pins = baseline.audit.unpack(plans[side])
            rate = meta["rate"]
            for row, raw in zip(events, records[side], strict=True):
                if raw is None:
                    continue
                total["measured"] += 1
                keys = ("isolated", "master")
                requests = [horizon.boundary(k, r, rate) for k, r in zip(keys, raw[:2])]
                if not any(requests):
                    continue
                i = row["slot"]
                item = next(reports, None)
                if item is None or item["position"] != [n, side, i]:
                    raise ValueError("Incomplete or reordered boundary measurements")
                for k, request in zip(keys, requests, strict=True):
                    if (item[k] is None) != (request is None):
                        raise ValueError("Missing or fabricated secondary read")
                result = horizon.supplement(row, raw, item, rate, pin=i in pins)
                outcomes[result["supplementary"]] += 1
                total["requested"] += 1
                for name, span in result["spans"].items():
                    total[name+"_tried"] += 1
                    total[name+"_agreed"] += span is not None
                if detail:
                    cases.append(dict(position=item["position"], direct=i in pins, **result))
    if next(reports, None) is not None:
        raise ValueError("Unbound supplementary evidence")
    return dict(cleared=False, totals=total, results=outcomes, cases=cases)


def run(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--detail", action="store_true")
    args = cli.parse_args(argv)
    print(json.dumps(score(baseline.read_bank(), reference(), detail=args.detail),
                     allow_nan=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
