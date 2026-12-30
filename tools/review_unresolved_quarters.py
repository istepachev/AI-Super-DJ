"""Audit disputed beat starts in the original stereo, without changing playback.

The first catalogue covers historic failure windows. The second includes
every remaining distinct unobserved r16 beat. One physical sample in one
file is one question, even when many transition windows include it. A stable
phase gap does not supply an attack time. A remeasured stereo event does not
identify a drum. Keep conflicts, negative controls and inaccessible borders.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from superdj import audio
from superdj.attack_recurrence import repeated_phase
from superdj.attack_rises import audit_rises
from superdj.history import content_hash
from superdj.pulse_bass_tap import bass_taps
from superdj.pulse_motif import repeated_changes
from superdj.pulse_recheck import remeasure
from superdj.pulse_rises import local_rises
from superdj.resource_limits import limit_scope, load_settings
from superdj.storage_budget import WorkBudget, validate_storage_path, workstation_policy
from tools.compare_pulse_windows import RATE, read_bank
from tools.pulse_replay_inputs import read_clocks
from tools.replay_pulse_archive import (_digest, _dump, _pcm_digest, _save,
                                        pipeline_hash, validate_manifest)


CATALOGUE = "3ca936086d6880e6d76ec48fc94444c0dd326bb4eabbe321f2a15c1160db1270"


def read_disputes():
    path = Path(__file__).with_name("pulse-quarters-v1.json")
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if _digest(data) != CATALOGUE:
        raise ValueError("Unexpected quarter catalogue")
    rows = json.loads(data)
    clocks = {p["window"]: p for p in read_clocks()}
    reference = {p["window"]: p["r16"] for p in read_bank()}
    missing = defaultdict(list)
    for window, item in clocks.items():
        for i in range(0, len(item["guides"]), 4):
            identity = item["source_sha256"], item["guides"][i]
            missing[identity].append(reference[window][i])
    seen = set()
    for group, w, slot, kind, observations in rows:
        meta = clocks[w]
        identity = meta["source_sha256"], meta["guides"][slot]
        if (group not in (159, 161) or identity in seen or slot % 4
                or reference[w][slot] is not None
                or kind not in ("instrument", "direct", "none")):
            raise ValueError("Invalid disputed position")
        seen.add(identity)
        if not any((k, i) == (w, slot) for k, i, *_ in observations):
            raise ValueError("No matching historical window")
        for key, index, reason, *_ in observations:
            alt = clocks[key]
            if ((alt["source_sha256"], alt["guides"][index]) != identity or index % 4
                    or reason not in ("no_verified_rise", "low_drum_energy", "boundary")):
                raise ValueError("Mismatched prior observation")
    if any(key not in seen and all(t is None for t in values) for key, values in missing.items()):
        raise ValueError("Disputed quarter missing from catalogue")
    return rows


def _index(rows, name="cells"):
    return {entry["slot"]: entry for entry in rows[name] if entry.get("frame") is not None}


def _position(slot, guide, detections, links, rise):
    findings = {}
    bounds = []
    for method, by_slot in detections.items():
        hit = by_slot.get(slot)
        if hit is None:
            continue
        if method == "rise" and (slot not in rise or not rise[slot]["passed"]):
            continue
        lo, hi = (rise[slot]["bounds"] if method == "rise" else hit["corroborating_frames"])
        t = hit["frame"]
        if not (lo <= t <= hi and (hi-lo)*4000 <= RATE):
            raise ValueError("Inconsistent source range")
        bounds.extend((lo, hi))
        findings[method] = [t-guide, lo-guide, hi-guide]
    width = max(bounds)-min(bounds) if bounds else None
    status = ("unobserved" if not bounds else "single" if len(findings) == 1
              else "competing" if width*4000 > RATE else "agree")
    return dict(slot=slot, offsets=findings, status=status, span_samples=width,
                repetition=dict(sorted(links[slot//4].items())))


def inspect_stereo(item, slots, signal):
    if _pcm_digest(signal) != item["source_pcm"]:
        raise ValueError("Source samples changed in "+item["window"])
    origin, meter = item["lo"], item["meter"]
    ticks = np.asarray(item["guides"], dtype=np.int64)-origin
    if not slots or any(i % 4 or i < 0 or i >= len(ticks) for i in slots):
        raise ValueError("Expected a non-empty selection of beat starts")
    common = dict(examine=slots, origin=origin)
    raw = {i: remeasure(signal, item["guides"][i], RATE, origin=origin) for i in slots}
    level = local_rises(signal, ticks, RATE, verify=True, **common)
    probes = audit_rises(signal, ticks, RATE, level, origin=origin)
    pattern = repeated_changes(signal, ticks, RATE, beats_per_bar=meter, inspect_borders=True, **common)
    taps = bass_taps(signal, ticks, RATE, beats_per_bar=meter, inspect_bass=True, **common)
    phase = repeated_phase(signal, ticks[::4], RATE, beats_per_bar=meter,
                           verify=True, examine=[i//4 for i in slots])
    links = defaultdict(Counter)
    for pair in phase["links"]:
        for end in ("first", "second"):
            links[pair[end]][pair["status"]] += 1
    detections = dict(stereo={i: v for i, v in raw.items() if v["frame"] is not None},
                      rise=_index(level), motif=_index(pattern),
                      tap=_index(taps), bass=_index(taps, "bass_phase"))
    rise = _index(probes)
    observations = [_position(i, item["guides"][i], detections, links, rise) for i in slots]
    return dict(advisory_only=True, window=item["window"], observations=observations,
                stereo=sorted(raw.items()), tap=taps, motif=pattern, level=level, probes=probes, phase=phase)


def _decode(group, ffmpeg):
    filename = Path(group[0]["path"])
    if not filename.is_absolute() or content_hash(filename) != group[0]["source_sha256"]:
        raise ValueError("Wrong audio recording for "+group[0]["window"])
    command = audio._command(filename, RATE, 2, ffmpeg)+["pipe:1"]
    pcm = np.frombuffer(subprocess.check_output(
        command, timeout=180, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)),
        dtype="<f4").reshape(-1, 2)
    for item in group:
        yield item, pcm[item["lo"]:item["stop"]]


def fingerprint():
    root = Path(__file__).resolve().parents[1]
    files = [Path(__file__), root/"superdj/attack_recurrence.py",
             root/"superdj/attack_rises.py", root/"superdj/attack_continuity.py"]
    return _digest(_dump([CATALOGUE, pipeline_hash(),
                          [_digest(p.read_bytes().replace(b"\r\n", b"\n")) for p in files]]))


def _checkpoint(out, item, slots, signature):
    path = out/(item["window"]+".json.gz")
    validate_storage_path(path)
    if path.resolve() != path:
        raise ValueError("Invalid local checkpoint")
    key = _digest(_dump([signature, item["binding"], item["source_pcm"], slots]))
    return path, key


def _load(path, key, window, slots):
    packet = json.loads(gzip.decompress(path.read_bytes()))
    report = packet["report"]
    if (packet["key"] != key or report["window"] != window or not report["advisory_only"]
            or [p["slot"] for p in report["observations"]] != slots
            or packet["digest"] != _digest(_dump([key, report]))):
        raise ValueError("Stale or incomplete source evidence for "+window)
    return report


def summarize(questions, evidence):
    totals = defaultdict(Counter)
    portable = []
    for group, w, slot, _, _ in questions:
        p = evidence[w, slot]
        hits, phase = p["offsets"], p["repetition"]
        counter = totals[group]
        counter["questions"] += 1
        counter[p["status"]] += 1
        counter.update(hits.keys())
        if phase.get("local"):
            counter["local_repeat"] += 1
        if not hits and phase.get("local"):
            counter["relative_only"] += 1
        portable.append([w, slot, p["status"], hits, phase])
    if len(portable) != len(evidence):
        raise ValueError("Unexpected stereo evidence count")
    return dict(advisory_only=True, catalogue=CATALOGUE, counts=totals, data=portable)


def _windows(items, slots, signature, out, read_only):
    pending = defaultdict(list)
    for item in items:
        w = item["window"]
        if w not in slots:
            continue
        path, key = _checkpoint(out, item, slots[w], signature)
        if path.is_file() or read_only:
            _load(path, key, w, slots[w])
        else:
            pending[item["source_sha256"]].append(item)
    return pending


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
    print("Stereo measurements", signature, len(pending), flush=True)
    begin = time.monotonic()
    with limit_scope(native=True):
        groups = sorted(pending.values(), key=lambda g: (len(g), g[0]["window"]))
        for n, group in enumerate(groups, 1):
            if (n-1) % 8 == 0:
                budget.check(100000000)
            for item, signal in _decode(group, policy["ffmpeg"]):
                w = item["window"]
                report = inspect_stereo(item, slots[w], signal)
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
