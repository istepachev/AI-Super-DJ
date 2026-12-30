"""Measure phrase contrasts independently of percussion labels and playback."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
from itertools import accumulate
import json
from pathlib import Path
import subprocess

import numpy as np

from superdj import attack_reprise as reprise
from superdj.resource_limits import limit_scope
from tools import benchmark_native_contexts as contexts


PAIRS = "650557fdae14e7d71a3e9bb8cbf013fae29a51e69ce388e6a8f82ac8ad979b95"
PROOF = "9572d69d6995d9714a4df43e5f1cf795dedd40a9c439d851fe4a8aaa7655f30a"


def read_bank():
    blob = gzip.decompress(Path(__file__).with_name("pulse-phrase-response-v1.json.gz").read_bytes())
    if hashlib.sha256(blob).hexdigest() != PROOF:
        raise ValueError("Changed phrase responses")
    return json.loads(blob)


def _index():
    blob = Path(contexts.__file__).with_name("pulse-pairs-v1.json").read_bytes()
    if hashlib.sha256(blob).hexdigest() != PAIRS:
        raise ValueError("Changed original pair measurements")
    pairs = json.loads(blob)
    cases = {p["key"]: p for p in contexts.read_cases()}
    for key in sorted(pairs):
        records, case = pairs[key], cases[key]
        steps = list(accumulate(case["clock"]))
        if (steps != [v["guide"] for v in records] or len(steps) % 4
                or case["meter"] not in (3, 4)):
            raise ValueError("Incompatible clock")
        yield key, case, records[::4]


def _offset(row):
    drums = [d for name, d in row["sounds"] if name == "drums"]
    if row["votes"] >= 4 and row["phase"] == "stable" and len(drums) == 1:
        return int(drums[0])


def pairs(rows, meter):
    """Choose one reference by musical distance, never by its measured success."""
    distances = [4, 8, 2, 1]
    # Keep the same metrical position on a shorter or interrupted phrase.
    # This fallback is identified separately and never upgrades the clock.
    other = (m for m in range(1, len(rows)//meter+1) if m not in distances)
    distances.extend(sorted(other, key=lambda count: (count % 2, count)))
    for k, row in enumerate(rows):
        ref = None
        for bars in (sign*n for n in distances for sign in (1, -1)):
            dest = k+bars*meter
            if 0 <= dest < len(rows):
                delta = _offset(rows[dest])
                if delta is not None:
                    ref = [dest+1, bars, row["guide"]+delta, rows[dest]["guide"]+delta]
                    break
        group = ("unresolved" if row["gap"] and not row["sounds"] else
                 "known" if _offset(row) is not None else "other")
        yield k+1, group, ref


def verified_stereo(key, case, paths, ffmpeg):
    """Read an authorized local source, checking both file and decoded windows."""
    digest = case["sha256"]
    path = Path(paths[digest])
    if not path.is_absolute() or contexts.content_hash(path) != digest:
        raise ValueError("Wrong audio recording for "+key)
    cmd = contexts.audio._command(path, contexts.RATE, 2, ffmpeg)+["pipe:1"]
    pcm = np.frombuffer(subprocess.check_output(
        cmd, timeout=180, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)),
        dtype="<f4").reshape(-1, 2)
    for start, stop, reserved, *_ in case["crops"]:
        if contexts._pcm_digest(pcm[start:stop]) != reserved:
            raise ValueError("Different source window")
    return pcm


def record(paths, ffmpeg):
    result = []
    for key, case, rows in _index():
        digest = case["sha256"]
        pcm = verified_stereo(key, case, paths, ffmpeg)
        data = []
        for i, group, ref in pairs(rows, case["meter"]):
            trial = None
            if ref:
                trial = reprise.compare(pcm, *ref[2:], contexts.RATE)
                reprise.assess(trial, contexts.RATE)
            data.append([i, group, ref, trial])
        result.append(dict(key=key, sha256=digest, observations=data))
        del pcm
    return dict(schema="phrase-response-v1", rate=contexts.RATE, pairs=PAIRS, cases=result)


def evaluate(data, *, detail=False):
    if (data["schema"] != "phrase-response-v1" or data["pairs"] != PAIRS
            or data["rate"] != contexts.RATE):
        raise ValueError("Invalid pair provenance")
    groups, scenes, gaps = {}, {}, []
    for (key, case, rows), scene in zip(_index(), data["cases"], strict=True):
        if scene["key"] != key or scene["sha256"] != case["sha256"]:
            raise ValueError("Wrong audio recording or order")
        evidence = []
        counts = Counter()
        planned = pairs(rows, case["meter"])
        for (i, group, ref), observed in zip(planned, scene["observations"], strict=True):
            if observed[:3] != [i, group, ref] or (observed[3] is None) != (ref is None):
                raise ValueError("Missing or reassigned test")
            item = dict(quarter=i, group=group, reference=ref[0] if ref else None,
                        bars=ref[1] if ref else None)
            totals = groups.setdefault(group, Counter())
            for counter in (totals, counts):
                counter["population"] += 1
            if ref:
                item["fallback"] = abs(ref[1]) not in (1, 2, 4, 8)
                score = reprise.assess(observed[3], contexts.RATE)
                item.update(score)
                for counter in (totals, counts):
                    counter.update([score["bass"], score["phase"]])
            else:
                totals["no_reference"] += 1
                counts["no_reference"] += 1
            if group == "unresolved":
                gaps.append(dict(item, key=key))
            if detail:
                evidence.append(item)
        scenes[key] = dict(counts=counts, detail=evidence)
    return dict(advisory_only=True, role_changed=False, playback_changed=False,
                groups=groups, cases=scenes, disputed=gaps)


def run(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--sources", type=Path, help="Local recording hashes mapped to absolute paths")
    cli.add_argument("--ffmpeg", default="ffmpeg")
    cli.add_argument("--detail", action="store_true")
    args = cli.parse_args(argv)
    original = read_bank()
    current = original
    with limit_scope(native=True):
        if args.sources is not None:
            current = record(json.loads(args.sources.read_text("utf-8-sig")), args.ffmpeg)
        report = evaluate(current, detail=args.detail)
    report.update(live=bool(args.sources), identical=current == original)
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return int(not report["identical"])


if __name__ == "__main__":
    raise SystemExit(run())
