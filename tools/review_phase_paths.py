"""Cross-check every measured bar repeat using the original eight stereo excerpts."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

from superdj import attack_phase_paths as edges, attack_recurrence
from superdj.resource_limits import limit_scope
from tools import review_phrase_response as phrase


RATE = phrase.contexts.RATE
SCHEMA = "phase-paths/1"
PROOF = "063f8531b74e8354b56dfe81762afb93c55c6fd5d3e7c889497a65de66021378"
BANK = Path(__file__).with_name("pulse-phase-paths-v1.json.gz")


def read_bank(path=BANK):
    with gzip.open(path, "rb") as f:
        blob = f.read()
    if hashlib.sha256(blob).hexdigest() != PROOF:
        raise ValueError("Changed relative measurements")
    return json.loads(blob)


def measure(paths, ffmpeg):
    recordings = []
    for key, case, rows in phrase._index():
        stereo = phrase.verified_stereo(key, case, paths, ffmpeg)
        guides = [row["guide"] for row in rows]
        result = attack_recurrence.repeated_phase(stereo, guides, RATE,
                                                 beats_per_bar=case["meter"], verify=True)
        recordings.append([key, case["sha256"], result])
        del stereo
    return dict(schema=SCHEMA, rate=RATE, inputs=phrase.PAIRS, recordings=recordings)


def score(data, *, detail=False):
    if data["schema"] != SCHEMA or data["rate"] != RATE or data["inputs"] != phrase.PAIRS:
        raise ValueError("Changed original recordings or clock")
    groups = {k: Counter() for k in ("unresolved", "known", "other")}
    totals, by_source, details = Counter(), {}, []
    for case_spec, (tag, digest, report) in zip(phrase._index(), data["recordings"], strict=True):
        key, case, rows = case_spec
        if key != tag or digest != case["sha256"]:
            raise ValueError("Wrong audio recording")
        guides = [r["guide"] for r in rows]
        offsets = [phrase._offset(r) for r in rows]
        meter = case["meter"]
        stride = 2 if meter == 4 else 3
        expected = sum(min((len(rows)-1-i)//stride, 8*meter//stride) for i in range(len(rows)))
        if report["examined"] != expected:
            raise ValueError("Incomplete cross-bar search")
        result = edges.compare(guides, offsets, report, RATE, meter)
        totals.update(result["edges"])
        summary = by_source[key] = Counter()
        for (i, label, _), row in zip(phrase.pairs(rows, case["meter"]), result["rows"], strict=True):
            actual = offsets[i-1]
            status = row["status"]
            summary[label+"_"+status] += 1
            counters = groups[label]
            counters["positions"] += 1
            counters[status] += 1
            counters["direct"] += bool(row["direct"])
            counters["closed"] += bool(row["closed"])
            counters["conflict"] += bool(row["conflict"])
            if actual is not None and status == "relative_only":
                error = max(abs(v-actual) for v in row["bounds"])
                verdict = ("within_250us" if error*4000 <= RATE else
                           "within_3ms" if error*1000 <= 3*RATE else "over_3ms")
                counters[verdict] += 1
            if detail:
                details.append(dict(key=key, quarter=i, group=label, observed=actual, **row))
    return dict(groups=groups, sources=by_source, edges=totals, details=details,
                advisory_only=True, playback_changed=False, cleared=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--detail", action="store_true")
    args = parser.parse_args()
    if args.sources:
        with limit_scope(native=True):
            bank = measure(json.loads(args.sources.read_text(encoding="utf-8-sig")), args.ffmpeg)
    else:
        bank = read_bank()
    print(json.dumps(score(bank, detail=args.detail), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
