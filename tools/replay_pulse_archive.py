"""Replay the private, licensed sources for the frozen r16 clocks.

The manifest is local. It contains paths, clocks and input fingerprints, never
expected positions. No audio leaves the process. A change to either the stereo
window or its original separated drum estimate invalidates the comparison.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import uuid

import numpy as np

from superdj import audio
from superdj.history import content_hash
from superdj.pulse_coherence import confirm
from superdj.pulse_cross_power import weak_partial
from superdj.pulse_delay import local_delay
from superdj.pulse_instruments import measure_accompaniment, rhythm_evidence
from superdj.pulse_joint import _guard
from superdj.pulse_partial import partial_onset
from superdj.resource_limits import limit_scope, load_settings
from superdj.review_events import analyze_percussion
from superdj.storage_budget import (WorkBudget, validate_storage_path,
                                    workstation_policy)
from tools.compare_pulse_windows import RATE, compare, measurement, read_bank
from tools.review_local_separator import isolate_views


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _pcm_digest(pcm):
    return _digest(memoryview(np.ascontiguousarray(pcm, dtype="<f4")).cast("B"))


def _dump(data):
    def convert(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(type(value).__name__)
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False,
                      default=convert).encode("utf-8")


def pipeline_hash():
    root = Path(__file__).resolve().parents[1]
    inputs = [Path(__file__).resolve(), root/"tools/review_local_separator.py",
              root/"tools/compare_pulse_windows.py", root/"superdj/audio.py"]
    for pattern in ("pulse*.py", "review*.py"):
        inputs.extend(sorted((root/"superdj").glob(pattern)))
    return _digest(_dump({p.name: _digest(p.read_bytes().replace(b"\r\n", b"\n"))
                          for p in inputs}))


def validate_manifest(items, bank):
    clocks = {row["window"]: row["binding"] for row in bank}
    if not isinstance(items, list) or len(items) != len(clocks):
        raise ValueError("Provide the complete local window manifest")
    for item in items:
        guides = item["guides"]
        signature = measurement(item["source_sha256"], item["meter"], item["role"],
                                guides, [None] * len(guides))["binding"]
        if signature != clocks.pop(item["window"], None) or signature != item["binding"]:
            raise ValueError("Unexpected, duplicate or changed clock")
        if (type(item["lo"]) is not int or type(item["stop"]) is not int
                or type(item["separate_clip"]) is not bool
                or not 0 <= item["lo"] <= guides[0] <= guides[-1] < item["stop"]):
            raise ValueError("Incorrect frame limits")
        for key in ("source_pcm", "drums_pcm"):
            digest = item[key]
            if (not isinstance(digest, str) or len(digest) != 64
                    or any(v not in "0123456789abcdef" for v in digest)):
                raise ValueError("Missing or invalid window fingerprint")
    return items


def _observed(row):
    return bool(row.get("event") and row.get("frame") is not None and not row.get("clipped"))


def extract(item, rows, length):
    """Preserve every empty position. Secondary attacks never fill a primary gap."""
    frames = []
    lo = item["lo"]
    last = -1
    for i, (row, guide) in enumerate(zip(rows, item["guides"], strict=True)):
        if row["slot"] != i or row["guide"] != guide-lo:
            raise ValueError("Detector changed the source clock")
        for secondary in row.get("secondary_onsets", ()):
            if (secondary["slot"] != i or secondary["action"] != "additional"
                    or not 0 <= secondary["frame"] < length):
                raise ValueError("Invalid secondary onset")
        if not _observed(row):
            frames.append(None)
            continue
        t = row["frame"]
        if not (isinstance(t, (int, np.integer)) and not isinstance(t, bool)
                and last < t < length and t == guide-lo+row["event"]["offset"]):
            raise ValueError("Invalid or unordered frame")
        frames.append(int(t)+lo)
        last = t
    return measurement(item["source_sha256"], item["meter"], item["role"],
                       item["guides"], frames)


def shift_checks(x, y, rows):
    """Use the archived r16 four displacements for each eligible proof."""
    reach, lag, short = [round(RATE*d) for d in (.089, .017, .0005)]
    tests, alarms, unscored = [], [], []
    methods = {"phase_onset": weak_partial, "partial_onset": partial_onset, "waveform": _guard}
    for i, row in enumerate(rows):
        primary = (row.get("event") or {}).get("proof")
        proofs = list(row.get("secondary_onsets", ()))
        if isinstance(primary, dict) and "action" in primary:
            proofs.insert(0, primary)
        for proof in proofs:
            t = proof["frame"]
            kind = proof.get("validation", {}).get("method", "waveform")
            key = [i, t, kind, proof["action"]]
            if t-reach-lag < 0 or t+reach+lag > len(y):
                unscored.append(key+["edge"])
                continue
            method = methods.get(kind, confirm)
            dry = x[t-reach:t+reach]
            strict = (kind == "partial_onset"
                      or proof.get("source_method") in ("variance", "isolated_step"))

            def accepts(shift):
                wet = y[t+shift-reach:t+shift+reach]
                if not method(dry, wet, reach, RATE):
                    return False
                broad = local_delay(dry, wet, reach, RATE)
                return abs(broad["lag"])*1000000 <= 125*RATE if broad else not strict

            if not accepts(0):
                unscored.append(key+["evidence"])
                continue
            tests.append(key)
            for shift in (-lag, lag, -short, short):
                if accepts(shift):
                    alarms.append(key+[shift])
    return dict(tested=tests, alarms=alarms, unscored=unscored)


def analyze_window(item, pcm, layers):
    drums = layers["drums"]
    if _pcm_digest(pcm) != item["source_pcm"] or _pcm_digest(drums) != item["drums_pcm"]:
        raise ValueError("Different source or drum waveform for "+item["window"])
    ticks = np.asarray(item["guides"], dtype=np.int64)-item["lo"]
    meter = item["meter"]
    rows = analyze_percussion(pcm, drums, ticks, RATE, beats_per_bar=meter)
    result = extract(item, rows, len(pcm))
    missing = np.array([not _observed(row) and not row.get("clipped") for row in rows])
    extra = []
    if missing.any():
        inst = measure_accompaniment(pcm, layers["bass"], layers["other"], ticks,
                                     RATE, beats_per_bar=meter, mask=missing)
        evidence = rhythm_evidence(rows, inst, RATE)
        extra = [[i, entry] for i, entry in enumerate(evidence)
                 if missing[i] and entry["evidence"]]
    checks = shift_checks(pcm, drums, rows)
    if _pcm_digest(pcm) != item["source_pcm"] or _pcm_digest(drums) != item["drums_pcm"]:
        raise ValueError("Analysis modified its inputs")
    return dict(window=item["window"], result=result, rows=rows,
                accompaniment=extra, controls=checks)


def _save(path, value):
    validate_storage_path(path)
    if path.resolve() != path or path.exists():
        raise FileExistsError(path)
    raw = _dump(value)
    temp = path.with_name(uuid.uuid4().hex+".partial")
    validate_storage_path(temp)
    try:
        with temp.open("xb") as stream:
            stream.write(gzip.compress(raw, compresslevel=3, mtime=0))
            stream.flush()
            os.fsync(stream.fileno())
        if gzip.decompress(temp.read_bytes()) != raw:
            raise OSError("Unverified checkpoint")
        temp.rename(path)
    finally:
        if temp.is_file():
            temp.unlink()


def _job(item, fingerprint, output):
    path = output/(item["window"]+".json.gz")
    validate_storage_path(path)
    if path.resolve() != path:
        raise ValueError("Invalid checkpoint path")
    ident = _digest(_dump([fingerprint, item]))
    return path, ident


def _load(item, path, ident):
    value = json.loads(gzip.decompress(path.read_bytes()))
    if (value.get("id") != ident or value["window"] != item["window"]
            or value["result"]["binding"] != item["binding"]
            or extract(item, value["rows"], value["length"]) != value["result"]):
        raise ValueError("Stale or inconsistent checkpoint "+path.name)
    return value


def _batch(group, policy, output, fingerprint):
    filename = Path(group[0]["path"])
    if content_hash(filename) != group[0]["source_sha256"]:
        raise ValueError("Source file changed for "+group[0]["window"])
    command = audio._command(filename, RATE, 2, policy["ffmpeg"])+["pipe:1"]
    pcm = np.frombuffer(subprocess.check_output(
        command, timeout=180, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)),
        dtype="<f4").reshape(-1, 2)

    def separate(signal):
        return isolate_views(signal, policy["gpu_devices"], views=("drums", "bass", "other"))

    whole = None
    for item in group:
        lo, stop = item["lo"], min(item["stop"], len(pcm))
        signal = pcm[lo:stop]
        if item["separate_clip"]:
            layers = separate(signal)
        else:
            if whole is None:
                whole = separate(pcm)
            layers = {k: v[lo:stop] for k, v in whole.items()}
        started = time.monotonic()
        value = analyze_window(item, signal, layers)
        path, ident = _job(item, fingerprint, output)
        value.update(id=ident, length=len(signal), elapsed=time.monotonic()-started)
        _save(path, value)
        _load(item, path, ident)
        print(item["window"], round(value["elapsed"], 2), "s",
              len(value["controls"]["alarms"]), "alarms", flush=True)


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--first", action="append", default=[], help="Prioritize a window's recording")
    parser.add_argument("--summarize", action="store_true", help="Require a complete replay without new analysis")
    args = parser.parse_args(argv)
    policy = workstation_policy()
    if not policy.get("storage_root") or not load_settings().enabled:
        parser.error("Configure a local working folder and resource limits first")
    bank = read_bank()
    items = validate_manifest(json.loads(args.manifest.read_text("utf-8-sig")), bank)
    output = args.output.resolve()
    validate_storage_path(output)
    budget = WorkBudget(int(policy["storage_max_gb"]*10**9), [Path(policy["storage_root"])])
    if not args.summarize:
        budget.check(1000000000)
        output.mkdir(exist_ok=True)
    fingerprint = pipeline_hash()
    print("Pipeline", fingerprint, flush=True)
    groups = defaultdict(list)
    priority = {}
    for item in items:
        key = item["source_sha256"]
        path, ident = _job(item, fingerprint, output)
        if path.is_file():
            _load(item, path, ident)
        else:
            groups[key].append(item)
        if item["window"] in args.first:
            priority[key] = min(priority.get(key, len(args.first)), args.first.index(item["window"]))
    if groups and args.summarize:
        parser.error("Incomplete replay")
    with limit_scope(native=True):
        for i, key in enumerate(sorted(groups, key=lambda k: priority.get(k, len(args.first)))):
            if i and i % 20 == 0:
                budget.check(80000000)
            group = groups[key]
            group.sort(key=lambda t: args.first.index(t["window"])
                       if t["window"] in args.first else len(args.first))
            print("Source", i+1, "of", len(groups), key[:10], flush=True)
            _batch(group, policy, output, fingerprint)
    candidates = []
    controls = defaultdict(int)
    for item in items:
        record = _load(item, *_job(item, fingerprint, output))
        candidates.append(record["result"])
        for k, values in record["controls"].items():
            controls[k] += len(values)
    result = compare(bank, candidates)
    print(json.dumps(dict(comparison=result, controls=controls), sort_keys=True))
    return int(result["requires_review"] or controls["alarms"] != 0)


if __name__ == "__main__":
    raise SystemExit(run())
