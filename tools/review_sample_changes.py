"""Audit all disputed absolute quarters for every independently visible change.

The central coordinate for each event and all failures remain in the
portable results. A successful test does not determine the instrument.
The catalogue never acquires new entries from passed detections.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

import numpy as np
from scipy import __version__ as scipy_version

from superdj.attack_samples import challenges, sample_review
from superdj.resource_limits import limit_scope, load_settings
from superdj.storage_budget import (StorageLimitError, WorkBudget, validate_storage_path,
                                    workstation_policy)
from tools.compare_pulse_windows import RATE, read_bank
from tools.pulse_replay_inputs import read_clocks
from tools.replay_pulse_archive import (_digest, _dump, _pcm_digest, _save, validate_manifest)
from tools.review_unresolved_quarters import (
    CATALOGUE, _checkpoint, _decode, _load, _windows, read_disputes)


def fingerprint():
    root = Path(__file__).resolve().parents[1]
    names = ("attack_samples", "pulse_sample_search", "pulse_spatial", "pulse_spectral",
             "pulse_bass_tap", "pulse_foreground", "review_percussion")
    files = [Path(__file__), *(root / "superdj" / (f+".py") for f in names)]
    return _digest(_dump([CATALOGUE, np.__version__, scipy_version, RATE,
                          [_digest(p.read_bytes().replace(b"\r\n", b"\n")) for p in files]]))


def inspect_window(item, slots, signal):
    if _pcm_digest(signal) != item["source_pcm"]:
        raise ValueError("Source samples changed in " + item["window"])
    ticks = np.asarray(item["guides"], dtype=np.int64) - item["lo"]
    if not slots or any(i % 4 or i < 0 or i >= len(ticks) for i in slots):
        raise ValueError("Expected complete interior quarter labels")
    report = sample_review(signal, ticks, RATE, origin=item["lo"], examine=slots)
    seen = {cell["slot"]: cell for cell in report["cells"]}
    for index in report["skipped"]:
        seen[index] = dict(slot=index, guide=item["guides"][index], skipped=True, events=[])
    if sorted(seen) != slots or not report["complete_failures"]:
        raise ValueError("Missing or repeated quarter")
    return dict(advisory_only=True, window=item["window"],
                observations=[seen[i] for i in slots])


def _event(event, guide, tests):
    review = event["audit"]
    frame = event["frame"]
    lo, hi = review["bounds"]
    checks = review["checks"]
    if (not review["complete"] or not lo <= frame <= hi
            or [(op, n) for op, n, *_ in checks] != list(tests)):
        raise ValueError("Skipped trial or inverted source interval")
    fail, absent = [], []
    deviations = [0]
    for i, (op, _, near, ok) in enumerate(checks):
        if near is None:
            if ok is not None:
                raise ValueError("A missing measurement was scored")
            absent.append(i)
            continue
        positive = op in ("move", "swap", "gain", "invert")
        if positive:
            expected = len(near) == 1 and near[0][1] == event["kind"]
            deviations.extend(d for d, _ in near)
        else:
            expected = not near
        if ok != expected or any(abs(d)*4000 > RATE for d, _ in near):
            raise ValueError("Inconsistent source challenge")
        if not ok:
            fail.append(i)
    if lo != frame+min(deviations) or hi != frame+max(deviations):
        raise ValueError("Incorrect signed bounds")
    valid = not (fail or absent) and (hi-lo)*4000 <= RATE
    if valid != review["passed"]:
        raise ValueError("Inconsistent acceptance")
    return [frame-guide, event["kind"], lo-guide, hi-guide, bool(event["assigned"]),
            valid, fail, absent]


def summarize(questions, evidence):
    tests = challenges(RATE)
    totals, data = defaultdict(Counter), []
    for group, w, slot, *_ in questions:
        row = evidence[w, slot]
        counter = totals[group]
        events = [_event(e, row["guide"], tests) for e in row["events"]]
        kept = sum(1 for e in events if e[4] and e[5])
        if row.get("skipped"):
            if events:
                raise ValueError("Candidate in skipped boundary")
            state = "boundary"
        else:
            if kept != row["verified"] or row["competing"] != (kept > 1):
                raise ValueError("Contradictory candidate count")
            state = "none" if not kept else "one" if kept == 1 else "multiple"
        counter.update({"positions": 1, state: 1, "candidates": len(events),
                        "kept": kept, "trials": len(tests)*len(events),
                        "out_of_bounds": sum(len(e[7]) for e in events)})
        data.append([w, slot, state, events])
    if len(data) != len(evidence):
        raise ValueError("Inconsistent quarter count")
    return dict(advisory_only=True, catalogue=CATALOGUE, counts=totals, data=data,
                columns=["offset", "method", "min", "max", "assigned", "stable",
                         "failed_indices", "absent_indices"], trials=tests)


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--summarize", action="store_true", help="Require every existing result")
    parser.add_argument("--save", type=Path, help="New portable JSON file under the working root")
    args = parser.parse_args(argv)
    policy = workstation_policy()
    if not policy.get("storage_root") or not load_settings().enabled:
        parser.error("Configure a local working folder and resource limits first")
    items = validate_manifest(json.loads(args.manifest.read_text("utf-8-sig")), read_bank())
    expected = {p["window"]: p for p in read_clocks()}
    if any(any(item[k] != v for k, v in expected[item["window"]].items()) for item in items):
        parser.error("Manifest does not match the r16 decoder clocks")
    out = args.output.absolute()
    validate_storage_path(out)
    if out.resolve() != out:
        parser.error("Use a direct working directory")
    budget = WorkBudget(int(policy["storage_max_gb"]*10**9), [Path(policy["storage_root"])])
    if not args.summarize:
        budget.check(1000000000)
        out.mkdir(exist_ok=True)
    questions = read_disputes()
    slots = defaultdict(list)
    for _, w, position, *_ in questions:
        slots[w].append(position)
    for selected in slots.values():
        selected.sort()
    signature = fingerprint()
    pending = _windows(items, slots, signature, out, args.summarize)
    print("Source sample tests", signature, len(pending), flush=True)
    begin = time.monotonic()
    with limit_scope(native=True):
        groups = sorted(pending.values(), key=lambda g: (len(g), g[0]["window"]))
        for n, group in enumerate(groups, 1):
            if (n-1) % 8 == 0:
                for retry in range(3):
                    try:
                        budget.check(100000000)
                        break
                    except StorageLimitError as error:
                        if "scan exceeded its time limit" not in str(error) or retry == 2:
                            raise
            for item, signal in _decode(group, policy["ffmpeg"]):
                w = item["window"]
                report = inspect_window(item, slots[w], signal)
                path, key = _checkpoint(out, item, slots[w], signature)
                _save(path, dict(key=key, report=report, digest=_digest(_dump([key, report]))))
                _load(path, key, w, slots[w])
                del signal, report
            if n % 5 == 0 or n == len(groups):
                print(n, len(groups), w, round(time.monotonic()-begin, 1), flush=True)
    records = {}
    for w, selected in slots.items():
        path, key = _checkpoint(out, expected[w], selected, signature)
        result = _load(path, key, w, selected)
        for p in result["observations"]:
            records[w, p["slot"]] = p
    output = summarize(questions, records)
    output["pipeline"] = signature
    if args.save:
        file = args.save.absolute()
        validate_storage_path(file)
        if file.resolve() != file or file.exists():
            parser.error("Specify a new output file in the local working root")
        data = _dump(output)
        with file.open("xb") as stream:
            stream.write(data)
        if file.read_bytes() != data:
            raise OSError("Unverified portable summary")
    print(_dump(output["counts"]).decode())
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
