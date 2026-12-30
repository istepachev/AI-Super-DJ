"""Audit instrument-specific controls across an existing full archive replay.

Keep the four generic tests and every omission. For the specialist proofs
also repeat the actual onset search with the drum signal displaced. Inspect
the independent source and layer evidence for lost or substantially moved
primary events. All frame numbers are local to the authenticated crop.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import subprocess

import numpy as np

from superdj import attack_controls, audio
from superdj.history import content_hash
from superdj.resource_limits import limit_scope, load_settings
from superdj.storage_budget import (StorageLimitError, WorkBudget,
                                    validate_storage_path, workstation_policy)
from tools.pulse_replay_report import _validate_controls
from tools.replay_pulse_archive import (RATE, _digest, _dump, _job, _load, _pcm_digest,
                                         _save, pipeline_hash, read_bank, validate_manifest)
from tools.review_local_separator import isolate_views


def _requests(old, record):
    """Select all specialist proofs independent of their generic scores."""
    controls = _validate_controls(record)
    tested = Counter(tuple(a) for a in controls["tested"])
    skipped = {tuple(key): why for *key, why in controls["unscored"]}
    expected = []
    for i, p, k in attack_controls.proofs(record["rows"]):
        key = (i, p["frame"], k, p["action"])
        if key in tested and key in skipped:
            raise ValueError("Ambiguous generic trial")
        expected.append([*key, attack_controls._seed(p, k), skipped.get(key, "tested")])
    changes = [[i, a, b] for i, (a, b) in enumerate(zip(
        old, record["result"]["offsets"], strict=True))
        if a is not None and (b is None or abs(a-b)*1000 > RATE*3)]
    return dict(proofs=expected, changes=changes)


def _identity(pipeline):
    files = (Path(attack_controls.__file__), Path(__file__))
    return _digest(_dump([pipeline] + [_digest(p.read_bytes().replace(b"\r\n", b"\n")) for p in files]))


def _check_trials(row):
    trials = row["trials"]
    if row["status"] in {"edge", "no_source_fit"}:
        if trials or row["passed"] is not False:
            raise ValueError("Invalid omission")
        return
    if [t[0] for t in trials] != [0, -816, 816, -24, 24]:
        raise ValueError("Missing or repeated challenge")
    first, *moved = [z for _, z in trials]
    for event in [first, *moved]:
        if event is not None and (type(event["frame"]) is not int or
                                  not abs(event["delay"])*10**6 <= 50*RATE):
            raise ValueError("Invalid measured delay")
    if first is None or first["frame"] != row["frame"]:
        status = "different_reference"
    elif any(x is not None for x in moved):
        status = "displaced_match"
    else:
        status = "verified"
    if row["status"] != status or row["passed"] is not (status == "verified"):
        raise ValueError("Inconsistent specialist verdict")


def _check(data, requests):
    if data["advisory_only"] is not True:
        raise ValueError("Cannot authorize a grid edit")
    for item, expected in zip(data["supplement"], requests["proofs"], strict=True):
        if [item[k] for k in ("slot", "frame", "kind", "action", "seed")] != expected[:5]:
            raise ValueError("Wrong detector or frame")
        _check_trials(item)
    if [p["slot"] for p in data["investigation"]] != [z[0] for z in requests["changes"]]:
        raise ValueError("Incomplete primary analysis")
    return data


def _checkpoint(path, ident, requests):
    packet = json.loads(gzip.decompress(path.read_bytes()))
    if packet["id"] != ident or _digest(_dump(packet["data"])) != packet["digest"]:
        raise ValueError("Stale specialist checkpoint")
    return _check(packet["data"], requests)


def _batch(group, policy, archive, pipeline):
    filename = Path(group[0][0]["path"])
    if content_hash(filename) != group[0][0]["source_sha256"]:
        raise ValueError("Source file changed")
    command = audio._command(filename, RATE, 2, policy["ffmpeg"])+["pipe:1"]
    pcm = np.frombuffer(subprocess.check_output(
        command, timeout=180, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)),
        dtype="<f4").reshape(-1, 2)

    def separate(signal):
        return isolate_views(signal, policy["gpu_devices"], views=("drums", "bass", "other"))["drums"]

    entire = None
    for item, path, ident, requests, source_id in group:
        record = _load(item, *_job(item, pipeline, archive))
        if _digest(_dump([record["rows"], record["controls"]])) != source_id:
            raise ValueError("Replay changed during the audit")
        span = slice(item["lo"], min(item["stop"], len(pcm)))
        source = pcm[span]
        if item["separate_clip"]:
            layer = separate(source)
        else:
            if entire is None:
                entire = separate(pcm)
            layer = entire[span]

        def verify():
            if (_pcm_digest(source) != item["source_pcm"] or
                    _pcm_digest(layer) != item["drums_pcm"] or record["length"] != len(source)):
                raise ValueError("Different audio for "+item["window"])

        verify()
        data = attack_controls.inspect(source, layer, record["rows"], RATE,
                                       investigate=[v[0] for v in requests["changes"]])
        verify()
        _save(path, dict(id=ident, data=data, digest=_digest(_dump(data))))
        _checkpoint(path, ident, requests)
        print(item["window"], len(data["supplement"]), len(data["investigation"]), flush=True)


def _budget(budget, request):
    for attempt in range(3):
        try:
            budget.check(request)
            return
        except StorageLimitError as error:
            if "scan exceeded its time limit" not in str(error) or attempt == 2:
                raise

def summary(entries):
    counts, decisions, reasons = Counter(), Counter(), Counter()
    by_method = defaultdict(Counter)
    tested = []
    changes = []
    for window, data, requests in entries:
        counts["windows"] += 1
        for row, expected in zip(data["supplement"], requests["proofs"], strict=True):
            generic = expected[-1]
            kind = row["kind"]
            decisions[row["status"]] += 1
            by_method[kind][row["status"]] += 1
            counts["proofs"] += 1
            counts["generic_"+generic] += 1
            counts["displaced_trials"] += max(0, len(row["trials"])-1)
            counts["displaced_matches"] += sum(y is not None for _, y in row["trials"][1:])
            if row["passed"] and generic != "tested":
                counts["verified_after_omission"] += 1
            tested.append([window, generic, row])
        for row, (_, before, after) in zip(data["investigation"], requests["changes"], strict=True):
            reasons[row["status"]] += 1
            counts["lost" if after is None else "moved"] += 1
            changes.append([window, before, after, row])
    return dict(counts=dict(counts), statuses=dict(decisions), reasons=dict(reasons),
                instruments={k: dict(v) for k, v in by_method.items()}, trials=tested,
                prior_changes=changes, advisory_only=True)


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("archive", type=Path, help="Complete replay_pulse_archive checkpoints")
    parser.add_argument("output", type=Path, help="Independent specialist checkpoints")
    parser.add_argument("--summarize", action="store_true", help="Require a complete existing run")
    parser.add_argument("--save", type=Path)
    args = parser.parse_args(argv)
    policy = workstation_policy()
    if not policy.get("storage_root") or not load_settings().enabled:
        parser.error("Configure a local working folder and resource limits first")
    bank = read_bank()
    items = validate_manifest(json.loads(args.manifest.read_text("utf-8-sig")), bank)
    if [t["window"] for t in items] != [p["window"] for p in bank]:
        parser.error("Use the archive's original order")
    archive, output = args.archive.resolve(), args.output.absolute()
    validate_storage_path(archive)
    validate_storage_path(output)
    if output.resolve() != output or output == archive:
        parser.error("Use a separate checkpoint directory")
    budget = WorkBudget(int(policy["storage_max_gb"]*10**9), [Path(policy["storage_root"])])
    if not args.summarize:
        _budget(budget, 500000000)
        output.mkdir(exist_ok=True)
    pipeline = pipeline_hash()
    fingerprint = _identity(pipeline)
    pending = defaultdict(list)
    receipts = []
    all_unscored = all_tested = all_alerts = 0
    for item, baseline in zip(items, bank, strict=True):
        checkpoint, replay_id = _job(item, pipeline, archive)
        record = _load(item, checkpoint, replay_id)
        requests = _requests(baseline["r16"], record)
        all_unscored += len(record["controls"]["unscored"])
        all_tested += len(record["controls"]["tested"])
        all_alerts += len(record["controls"]["alarms"])
        if not requests["proofs"] and not requests["changes"]:
            continue
        source_id = _digest(_dump([record["rows"], record["controls"]]))
        binding = _digest(_dump([fingerprint, replay_id, requests, source_id]))
        path, ident = _job(item, binding, output)
        receipts.append((item["window"], path, ident, requests))
        if path.is_file():
            _checkpoint(path, ident, requests)
        else:
            pending[item["source_sha256"]].append((item, path, ident, requests, source_id))
    if args.summarize and pending:
        parser.error("Incomplete specialist run")
    with limit_scope(native=True):
        for i, group in enumerate(pending.values()):
            if i and i % 20 == 0:
                _budget(budget, 80000000)
            print("Source", i+1, "of", len(pending), flush=True)
            _batch(group, policy, archive, pipeline)
    result = summary((w, _checkpoint(p, ident, r), r) for w, p, ident, r in receipts)
    result.update(version=1, pipeline=pipeline, specialist=fingerprint,
                  generic=dict(tested=all_tested, unscored=all_unscored, alarms=all_alerts))
    if args.save:
        dst = args.save.absolute()
        validate_storage_path(dst)
        if dst.resolve() != dst or not dst.parent.is_dir():
            parser.error("Invalid report destination")
        body = _dump(result)+b"\n"
        with dst.open("xb") as f:
            f.write(body)
        if dst.read_bytes() != body:
            raise OSError("Unverified specialist export")
    print(_dump({k: v for k, v in result.items() if k not in ("trials", "prior_changes")}).decode())
    return int(bool(all_alerts or result["counts"].get("displaced_matches") or
                    result["statuses"].get("verified", 0) != result["counts"].get("proofs", 0) or
                    all_unscored != result["counts"].get("verified_after_omission", 0)))


if __name__ == "__main__":
    raise SystemExit(run())
