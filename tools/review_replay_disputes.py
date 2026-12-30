"""Audit disputed clocks on the original stereo. The output is advisory.

Use the initial replay receipts to authenticate the clocks and the primary
and additional displacement controls. Never substitute a later detector's
answer when the old replay is missing. Offline scoring needs no audio.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from superdj import attack_consistency as audit, audio
from superdj.history import content_hash
from superdj.resource_limits import limit_scope, load_settings
from superdj.storage_budget import validate_storage_path, workstation_policy
from tools.pulse_replay_report import _validate_controls
from tools.pulse_replay_inputs import read_clocks
from tools.replay_pulse_archive import RATE, _digest, _dump, _job, _load, _pcm_digest
from tools.review_overlapping_guides import LIMIT, _alternatives, compare


ROOT = Path(__file__).resolve().parent
SCHEMA = "source-disputes-v1"


def _read(path):
    raw = path.read_bytes()
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    return json.loads(raw.decode("utf-8-sig"))


def frozen():
    delta = _read(ROOT/"pulse-replay-v2.json")
    additions = _read(ROOT/"pulse-overlap-replay-v1.json")
    overlap = compare(delta, extra=additions["additional"])
    if any(overlap[k] != additions[k] for k in ("measurements_sha256", "replay")):
        raise ValueError("Unbound overlap data")
    return delta, overlap


def _primary(record, slot):
    """Match the exact tested primary, not a secondary sound at this slot."""
    row = record["rows"][slot]
    proof = (row.get("event") or {}).get("proof") or {}
    frame = row.get("frame")
    if (frame is None or not isinstance(proof, dict) or proof.get("frame") != frame
            or row.get("clipped")
            or proof.get("action") in {None, "additional"}):
        return False
    controls = record["controls"]
    match = [key for key in controls["tested"] if key[0] == slot and key[1] == frame
             and key[3] == proof["action"]]
    return len(match) == 1 and not any(
        item[:2] == [slot, frame] for item in controls["alarms"])


def _windows(locations, guide, mask, extra):
    if (type(mask) is not list or len(mask) != len(locations)
            or any(type(flag) is not bool for flag in mask)):
        raise ValueError("Invalid control mask")
    out = []
    for (name, slot, old, current), passed in zip(locations, mask, strict=True):
        if current is None:
            if passed:
                raise ValueError("Tested missing primary")
            out.append([])
            continue
        group = [(guide+current,)*3+(passed,)]
        for t, lo, hi in extra.get((name, slot), []):
            group.append((guide+t, guide+lo, guide+hi, True))
        out.append(group)
    return out


def _index(overlap):
    extra = defaultdict(list)
    for name, i, *span in overlap["additional"]:
        extra[name, i].append(span)
    return extra


def _entry_key(detail):
    source, guide = detail[:2]
    return _digest(_dump([source, guide]))


def score(data, overlap, *, details=False):
    if (data["schema"] != SCHEMA or data["rate"] != RATE
            or data["overlap"] != overlap["measurements_sha256"]
            or data["replay"] != overlap["replay"]
            or len(data["records"]) != len(overlap["details"])):
        raise ValueError("Different source clocks or incomplete audit")
    extra = _index(overlap)
    counts, sections, groups = Counter(), defaultdict(Counter), Counter()
    items = []
    for detail, (key, mask, trials) in zip(overlap["details"], data["records"], strict=True):
        _, guide, old, new, category, locations = detail
        if key != _entry_key(detail):
            raise ValueError("Wrong guide or recording")
        groups[category] += 1
        windows = _windows(locations, guide, mask, extra)
        decision = audit.decide(trials, guide, RATE, windows)
        if category == "incomplete" and decision["frame"] is not None:
            raise ValueError("An incomplete clock cannot be resolved by a probe")
        state = decision["status"]
        sections[category][state] += 1
        sections["all"][state] += 1
        if (old or 0) <= LIMIT < (new or 0):
            sections["introduced"][state] += 1
        counts["cells"] += 1
        counts["found"] += decision["n"]
        counts["unobserved"] += decision["missing"]
        counts["boundary"] += decision["outside"]*5
        if details:
            items.append(dict(key=key, category=category, **decision))
    return dict(advisory_only=True, counts=dict(counts), groups=dict(groups),
                statuses={k: dict(v) for k, v in sections.items()}, details=items)


def _bindings(items, overlap, root, pipeline):
    extra = _index(overlap)
    requested = defaultdict(dict)
    for source, guide, _, _, _, locations in overlap["details"]:
        for name, slot, old, current in locations:
            requested[name][slot] = (source, guide, current)
    tested = {}
    files = defaultdict(list)
    for item in items:
        name = item["window"]
        if name not in requested:
            continue
        record = _load(item, *_job(item, pipeline, root))
        _validate_controls(record)
        for i, (sha, guide, current) in requested.pop(name).items():
            if (item["source_sha256"] != sha or item["guides"][i] != guide
                    or record["result"]["offsets"][i] != current
                    or _alternatives(record, i) != extra.get((name, i), [])):
                raise ValueError("Changed observation at "+name)
            tested[name, i] = _primary(record, i)
        files[item["source_sha256"]].append((item, record["length"]))
    if requested:
        raise ValueError("Missing original clocks")
    return files, tested


def _decode(group, ffmpeg):
    first = group[0][0]
    filename = Path(first["path"])
    if content_hash(filename) != first["source_sha256"]:
        raise ValueError("Source file changed")
    cmd = audio._command(filename, RATE, 2, ffmpeg)+["pipe:1"]
    pcm = np.frombuffer(subprocess.check_output(
        cmd, timeout=180, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)),
        dtype="<f4").reshape(-1, 2)
    for item, length in group:
        part = pcm[item["lo"]:item["stop"]]
        if len(part) != length or _pcm_digest(part) != item["source_pcm"]:
            raise ValueError("Changed stereo for "+item["window"])
    return pcm


def build(manifest, checkpoints, delta, overlap, ffmpeg):
    entries = _read(manifest)
    if [{k: v for k, v in x.items() if k != "path"} for x in entries] != read_clocks():
        raise ValueError("Wrong input manifest")
    root = checkpoints.resolve()
    validate_storage_path(root)
    files, tested = _bindings(entries, overlap, root, delta["pipeline"])
    by_source = defaultdict(list)
    for i, row in enumerate(overlap["details"]):
        by_source[row[0]].append((i, row))
    records = [None]*len(overlap["details"])
    for seq, (sha, group) in enumerate(by_source.items(), 1):
        print("Stereo", seq, "of", len(by_source), "guides", len(group), file=sys.stderr, flush=True)
        wave = _decode(files[sha], ffmpeg)
        for i, row in group:
            mask = [tested[name, slot] for name, slot, _, _ in row[-1]]
            records[i] = [_entry_key(row), mask, audit.measure(wave, row[1], RATE)]
        del wave
    return dict(schema=SCHEMA, rate=RATE, replay=overlap["replay"],
                overlap=overlap["measurements_sha256"], records=records)


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args(argv)
    delta, overlap = frozen()
    if args.report:
        if args.save or args.manifest or args.checkpoints:
            parser.error("Choose either offline scoring or live measurement")
        data = _read(args.report)
    else:
        if not (args.manifest and args.checkpoints and args.save):
            parser.error("Need local sources, original checkpoints and a new report")
        output = args.save.absolute()
        validate_storage_path(output)
        if output.resolve() != output or not output.parent.is_dir() or output.exists():
            parser.error("Invalid report destination")
        policy = workstation_policy()
        if not policy.get("storage_root") or not load_settings().enabled:
            parser.error("Configure a local working folder and resource limits first")
        with limit_scope(native=True):
            data = build(args.manifest, args.checkpoints, delta, overlap, policy["ffmpeg"])
        score(data, overlap)
        raw = _dump(data)+b"\n"
        with output.open("xb") as stream:
            stream.write(gzip.compress(raw, mtime=0) if output.suffix == ".gz" else raw)
        if _read(output) != data:
            raise OSError("Unverified report")
    print(_dump(score(data, overlap, details=args.details)).decode())
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
