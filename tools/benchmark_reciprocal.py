"""Rescore bidirectional stereo readings on the immutable dry-deck clocks."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re

from superdj import onset_dry as early, onset_review as checks
from superdj import onset_reciprocal as search, onset_route as route
from tools import benchmark_dry_pairs as clean, review_dry_pair as dry


PROOF = "2eeaa5502d3bbe85944a1afa5d8e844efa1a14286c1887ac5d5dc12f29928a0a"


def read_bank():
    blob = gzip.decompress(Path(__file__).with_name("pulse-reciprocal-v1.json.gz").read_bytes())
    if hashlib.sha256(blob).hexdigest() != PROOF:
        raise ValueError("Changed reciprocal trials")
    return json.loads(blob)


def _proof(stream, n, side, i):
    row = next(stream, None)
    if row is None or len(row) != 5 or row[:3] != [n, side, i]:
        raise ValueError("Missing or reordered reciprocal readings")
    hashes = row[3]
    if (len(hashes) != 2 or hashes[0] == hashes[1] or
            not all(re.fullmatch(r"[a-f0-9]{64}", s) for s in hashes)):
        raise ValueError("Expected distinct source and deck crop fingerprints")
    return row[4]


def evaluate(data, *, detail=False):
    if data["schema"] != "reciprocal-v1" or data["isolated"] != clean.ISOLATED:
        raise ValueError("Unexpected isolated baseline")
    stream = iter(data["receipts"])
    totals, kinds, failed, nulls = (Counter() for _ in range(4))
    stamps, details, additional = [], [], []
    for n, paths, ledgers in clean.baseline.plans(clean.baseline.read_bank()):
        plan = clean.before(paths)
        rate = plan["rate"]
        rows = dry.unpack(plan)
        records = {s: [v[0] if v else None for v in ledgers[s]] for s in "ab"}
        stamps.append([n, dry.identity(plan), dry.identity(records)])
        for side in "ab":
            size = plan[side]["output_frames"][-1]
            for i in dry.return_slots(rows[side], records[side], size, rate):
                old = records[side][i]
                row = rows[side][i]
                trial = _proof(stream, n, side, i)
                outcome = search.compare(old, trial, rate)
                status = outcome["status"]
                totals[status] += 1
                if status == "unconfirmed":
                    failed[str(outcome["failed_at"])] += 1
                if status == "ambiguous":
                    nulls.update(outcome["alarms"])
                item = dict(sequence=n, side=side, slot=i, role=row["role"], result=outcome)
                if status == "additional":
                    kinds[row["role"]] += 1
                    target = checks.shifted_target(row, i in plan[side]["pins"])
                    residual = route.residual(target, outcome["samples"])
                    item["relative_to_plan"] = early._disposition(residual, rate, 1)
                    additional.append(item)
                if detail:
                    details.append(item)
    if dry.identity(stamps) != clean.ISOLATED or next(stream, None) is not None:
        raise ValueError("Changed isolated readings or unexpected observations")
    return dict(advisory_only=True, cleared=False, master_checked=False, playback_changed=False,
                proof=PROOF, totals=totals, roles=kinds, failed_at=failed, vetoes=nulls,
                additional=additional, rows=details)


def run(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--detail", action="store_true")
    args = cli.parse_args(argv)
    print(json.dumps(evaluate(read_bank(), detail=args.detail), allow_nan=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
