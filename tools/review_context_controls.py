"""Recheck specialist and changed hits on the same five real waveform crops.

Read the signed receipts from benchmark_native_contexts. Never ask a new
separator to recreate timings, only its authenticated audio layers. A report
with a different detector identity is not evidence for the current version.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
from itertools import accumulate
import json
from pathlib import Path
import subprocess

import numpy as np

from superdj import attack_controls
from tools import benchmark_native_contexts as contexts
from tools import review_archive_controls as specialist
from tools.replay_pulse_archive import _dump, _digest, _pcm_digest, _save

RATE = contexts.RATE


def changes(case, observed, k):
    """Investigate only native losses and movements of previous group votes."""
    affected = []
    for i, (a, b) in enumerate(zip(case["r16"], observed, strict=True)):
        if not a[2] or (b[2] and abs(a[1]-b[1])*4000 <= RATE):
            continue
        before, after = a[3][k], b[3][k]
        if before is not None and (after is None or abs(before-after)*4000 > RATE):
            affected.append([i, before, after])
    return affected


def inputs(folder, case, pipeline):
    crops = []
    for k in range(5):
        key = case["key"]
        file = folder/f"{key}-{k}.json.gz"
        contexts.validate_storage_path(file)
        if file != file.resolve():
            raise ValueError("Invalid receipt location")
        ident = _digest(_dump([pipeline, key, k]))
        crops.append(contexts._read(file, ident))
    measured = contexts._combine(case, crops)
    items = []
    for k, item in enumerate(crops):
        lane = item["pass"]
        first, stop = case["crops"][k][:2]
        if lane["start"] != first or lane["stop"] != stop:
            raise ValueError("Inconsistent source boundaries")
        row = dict(lane, controls=item["controls"], result=dict(
            offsets=[v[3][k] for v in measured["observed"]]))
        req = specialist._requests([v[3][k] for v in case["r16"]], row)
        req["changes"] = changes(case, measured["observed"], k)
        items.append((lane["rows"], item["controls"], req))
    return measured, items


def _is_required(req):
    return bool(req["proofs"] or req["changes"])


def _identity(pipeline, case, k, rows, controls, req):
    return _digest(_dump([pipeline, case["key"], case["crops"][k], rows, controls, req]))


def _read_pcm(case, policy, paths):
    digest = case["sha256"]
    path = Path(paths[digest])
    if not path.is_absolute() or contexts.content_hash(path) != digest:
        raise ValueError("Wrong audio recording for "+case["key"])
    cmd = contexts.audio._command(path, RATE, 2, policy["ffmpeg"])+["pipe:1"]
    return np.frombuffer(subprocess.check_output(
        cmd, timeout=180, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)),
        dtype="<f4").reshape(-1, 2)


def _recheck(pcm, crop, devices, rows, req):
    a, b, x, y = crop
    source = pcm[a:b]
    if len(source) != b-a or _pcm_digest(source) != x:
        raise ValueError("Source samples changed")
    drums = contexts.isolate_for_review(source, devices)
    if _pcm_digest(drums) != y:
        raise ValueError("Separated samples changed")
    data = attack_controls.inspect(source, drums, rows, RATE,
                                   investigate=[v[0] for v in req["changes"]])
    if _pcm_digest(source) != x or _pcm_digest(drums) != y:
        raise ValueError("Detector edited its inputs")
    return specialist._check(data, req)


def _entry(path, ident, requests):
    value = json.loads(gzip.decompress(path.read_bytes()))
    if value["id"] != ident or value["digest"] != _digest(_dump(value["data"])):
        raise ValueError("Changed specialist receipt")
    return specialist._check(value["data"], requests)


def audit(cases, folder, out, pipeline, policy, paths, budget):
    results = {}
    packets = {}
    for case in cases:
        key = case["key"]
        pcm = None
        measured, items = inputs(folder, case, pipeline)
        results[key] = measured
        records = []
        for k, (rows, controls, req) in enumerate(items):
            data = None
            if _is_required(req):
                ident = _identity(pipeline, case, k, rows, controls, req)
                path = out/f"{key}-{k}.json.gz"
                contexts.validate_storage_path(path)
                if path.resolve() != path:
                    raise ValueError("Invalid specialist receipt location")
                if not path.is_file():
                    if paths is None:
                        raise ValueError("Missing specialist control")
                    budget.check(50000000)
                    if pcm is None:
                        pcm = _read_pcm(case, policy, paths)
                    data = _recheck(pcm, case["crops"][k], policy["gpu_devices"], rows, req)
                    _save(path, dict(id=ident, data=data, digest=_digest(_dump(data))))
                data = _entry(path, ident, req)
            records.append(dict(key=key, crop=k, controls=controls, requested=req, measured=data))
        packets[key] = records
        print(key, sum(r["measured"] is not None for r in records), flush=True)
    return dict(bank=contexts.BANK, pipeline=pipeline, measurements=results, packets=packets,
                schema="context-controls-v1", advisory_only=True)


def _verify_crop(case, report, k, packet):
    key = case["key"]
    if packet["crop"] != k or packet["key"] != key:
        raise ValueError("Mismatched audio crop")
    req, raw, data = packet["requested"], packet["controls"], packet["measured"]
    if changes(case, report["observed"], k) != req["changes"]:
        raise ValueError("Incomplete position review")
    if _is_required(req) != (data is not None):
        raise ValueError("Missing or fabricated specialist receipt")
    if set(raw) != {"tested", "alarms", "unscored"}:
        raise ValueError("Missing challenge results")
    first, stop = case["crops"][k][:2]
    all_trials = Counter(tuple(a) for a in raw["tested"])
    skipped = Counter(tuple(t[:4]) for t in raw["unscored"])
    for i, frame, kind, action in all_trials+skipped:
        if not (0 <= i < len(case["clock"]) and 0 <= frame < stop-first and kind and action):
            raise ValueError("Invalid generic control position")
    alarms = Counter(tuple(v) for v in raw["alarms"])
    if any(v[-1] not in {-816, 816, -24, 24} or n > all_trials[v[:-1]]
           for v, n in alarms.items()):
        raise ValueError("Invalid generic alarm")
    expected = Counter(tuple(v[:4]) for v in req["proofs"] if v[-1] == "tested")
    omissions = Counter(tuple(v[:4]+v[5:]) for v in req["proofs"] if v[-1] != "tested")
    if expected-all_trials or omissions != Counter(tuple(t) for t in raw["unscored"]):
        raise ValueError("Incomplete omission review")
    if data is not None:
        specialist._check(data, req)
        ticks = list(accumulate(case["clock"]))
        for (i, _, after), proof in zip(req["changes"], data["investigation"], strict=True):
            if after is not None and proof["current"] != ticks[i]+after-first:
                raise ValueError("Wrong absolute attack position")
    return Counter({name: len(row) for name, row in raw.items()})


FROZEN = "b62c4efe60428fb4e34c98c699df5f82f31036d66a910685f4e1f1e0d58e78fd"


def reference():
    file = Path(__file__).with_name("pulse-context-controls-v1.json.gz")
    blob = gzip.decompress(file.read_bytes())
    if _digest(blob) != FROZEN:
        raise ValueError("Changed native control bank")
    return json.loads(blob)


def _verify_auxiliary(case, report):
    length = len(case["clock"])
    counts = Counter(no_change=length-len(report["cues"]))
    seen = set()
    for slot, status, frame in report["cues"]:
        if (type(slot) is not int or not 0 <= slot < length or slot in seen or
                status not in {"repeatable_for_review", "not_repeated", "protected_or_competing"}
                or (type(frame) is int) != (status == "repeatable_for_review")):
            raise ValueError("Invalid auxiliary listening cue")
        seen.add(slot)
        counts[status] += 1
    if counts != Counter(report["review_only"]):
        raise ValueError("Incomplete listening report")
    seen.clear()
    totals = Counter()
    for slot, method, outcome, _, _, _, votes, noise in report["layers"]:
        key = slot, method
        if (type(slot) is not int or not 0 <= slot < length or key in seen
                or any(len(set(v)) != len(v) or not set(v) <= set(range(5))
                       for v in (votes, noise))):
            raise ValueError("Invalid layer votes")
        seen.add(key)
        totals[outcome] += 1
    if totals != Counter(report["layer_counts"]):
        raise ValueError("Missing or repeated layer checks")


def score(cases, body):
    if (body["schema"] != "context-controls-v1" or body["advisory_only"] is not True
            or body["bank"] != contexts.BANK or not body["pipeline"]):
        raise ValueError("Mismatched context collection")
    reports = body["measurements"]
    native = contexts.summary(cases, reports)
    if set(reports) != set(body["packets"]):
        raise ValueError("Missing specialist group")
    entries = []
    for case in cases:
        key = case["key"]
        report = reports[key]
        _verify_auxiliary(case, report)
        counts = Counter()
        for k, packet in zip(range(5), body["packets"][key], strict=True):
            counts.update(_verify_crop(case, report, k, packet))
            if packet["measured"] is not None:
                entries.append((f"{key}-{k}", packet["measured"], packet["requested"]))
        if dict(counts) != report["controls"]:
            raise ValueError("Replayed control counts differ")
    extra = specialist.summary(entries)
    del extra["trials"], extra["prior_changes"]
    return dict(native=native, specialist=extra, advisory_only=True)


def run(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", nargs="?", type=Path, help="Five measurements per case")
    cli.add_argument("output", nargs="?", type=Path, help="Directory for additional measurements")
    cli.add_argument("--sources", type=Path, help="Map of exact file hashes to local recordings")
    cli.add_argument("--save", type=Path, help="New .json.gz report within the private work folder")
    args = cli.parse_args(argv)
    cases = contexts.read_cases()
    if args.archive is None and not (args.output or args.sources or args.save):
        bank = reference()
        print(_dump(dict(pipeline=bank["pipeline"], **score(cases, bank))).decode())
        return 0
    if not (args.archive and args.output):
        cli.error("Supply both input and output directories for a new check")
    policy = contexts.workstation_policy()
    if not policy.get("storage_root") or not contexts.load_settings().enabled:
        cli.error("Configure a local working folder and resource limits first")
    folder, out = args.archive.absolute(), args.output.absolute()
    for path in (folder, out):
        contexts.validate_storage_path(path)
        if path.resolve() != path:
            cli.error("Invalid evidence location")
    if folder == out or not folder.is_dir():
        cli.error("Use separate directories for the original and additional records")
    paths = None
    budget = contexts.WorkBudget(int(policy["storage_max_gb"]*10**9), [Path(policy["storage_root"])])
    if args.sources:
        if not policy.get("gpu_devices"):
            cli.error("Use the configured separator")
        paths = json.loads(args.sources.read_text("utf-8-sig"))
        budget.check(1000000000)
        out.mkdir(exist_ok=True)
    with contexts.limit_scope(native=True):
        result = audit(cases, folder, out, contexts.fingerprint(), policy, paths, budget)
        scores = score(cases, result)
    if args.save:
        file = args.save.absolute()
        contexts.validate_storage_path(file)
        if file.resolve() != file or file.exists() or file.suffixes[-2:] != [".json", ".gz"]:
            cli.error("Choose a new .json.gz report under the working root")
        blob = _dump(result)
        budget.check(len(blob)+10000000)
        with file.open("xb") as stream:
            stream.write(gzip.compress(blob, mtime=0))
        if gzip.decompress(file.read_bytes()) != blob:
            raise OSError("Unverified saved report")
    print(_dump(scores).decode())
    return int(bool(scores["native"]["controls"].get("alarms")
                    or any(v for k, v in scores["specialist"]["statuses"].items()
                           if k != "verified")))


if __name__ == "__main__":
    raise SystemExit(run())
