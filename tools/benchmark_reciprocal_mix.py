"""Supplement the dry reciprocal search with independent stereo master checks."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re

from superdj import onset_reciprocal as search, onset_reciprocal_mix as checks
from tools import benchmark_reciprocal as dry, benchmark_dry_pairs as clean
from tools import review_dry_pair as clock


PROOF = "4db880296094a4cd13ed2d230089dcd99bf305d15b5e72d5718ad3bcb857f965"


def read_bank():
    blob = gzip.decompress(Path(__file__).with_name("pulse-reciprocal-mix-v1.json.gz").read_bytes())
    if hashlib.sha256(blob).hexdigest() != PROOF:
        raise ValueError("Changed reciprocal mix readings")
    return json.loads(blob)


def _proof(stream, n, s, i, plan, source):
    item = next(stream, None)
    if item is None or item[:4] != [n, s, i, clock.identity(plan)]:
        raise ValueError("Wrong mix, source, deck or order")
    hashes, report = item[4:]
    if (len(hashes) != 2 or len(set(hashes+source)) != 4
            or not all(re.fullmatch(r"[a-f0-9]{64}", w) for w in hashes)):
        raise ValueError("Expected distinct readback crops")
    if "dry" in report:
        raise ValueError("Replacement dry observation")
    return report


def evaluate(data):
    if (data["schema"] != "reciprocal-mix-v1" or data["dry"] != dry.PROOF
            or data["baseline"] != clean.baseline.PROOF):
        raise ValueError("Unexpected baseline")
    trials = iter(data["cases"])
    isolated = iter(dry.read_bank()["receipts"])
    totals, results = Counter(), []
    for n, paths, ledgers in clean.baseline.plans(clean.baseline.read_bank()):
        plan = clean.before(paths)
        rate, rows = plan["rate"], clock.unpack(plan)
        for side in "ab":
            size = paths[side]["frames"]
            originals = [v[0] if v else None for v in ledgers[side]]
            for i in clock.return_slots(rows[side], originals, size, rate):
                record = next(isolated)
                proof = dry._proof(iter([record]), n, side, i)
                before = search.compare(originals[i], proof, rate)
                if before["status"] not in {"additional", "search_boundary"}:
                    continue
                mix = _proof(trials, n, side, i, paths[side], record[3])
                item = checks.assess(rows[side][i], ledgers[side][i], dict(mix, dry=proof),
                                     rate, i in paths[side]["pins"])
                totals[item["status"]] += 1
                results.append(dict(sequence=n, side=side, slot=i, dry=before["status"], result=item))
    if next(trials, None) is not None or next(isolated, None) is not None:
        raise ValueError("Unexpected reciprocal trials")
    return dict(advisory_only=True, cleared=False, playback_changed=False, sha256=PROOF,
                counts=totals, cases=results)


def run(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    print(json.dumps(evaluate(read_bank()), allow_nan=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
