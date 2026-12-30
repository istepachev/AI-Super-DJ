"""Re-score signed, per-cell observations without storing any source audio.

Produce an evidence file from a complete --details report. Timings are
signed offsets from the cell clock. Unknown, initial, adjudicated, fast
and additional instrument marks remain distinct. The independent panel
requires fresh separation. No best-of-candidates scoring is available.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re

from tools.benchmark_pulse_choice import read_bank
from tools.benchmark_separated_onsets import BANKS, RATE, read_cases, summarize


TIMES = ("expected", "raw_primary", "previous", "original", "quick", "first", "instrument")
COLUMNS = ("slot", "guide", "kind", *TIMES, "reason", "evidence", "method", "focus_method")
SCHEMA = "separated-trials-v1"
ROOT = Path(__file__).resolve().parents[1]


def build_id():
    """Fingerprint the listening pass, local separator and probe generator."""
    files = [f"superdj/attack_{name}.py" for name in (
        "refinement", "arbitration", "secondary", "sweep", "tonal", "bass", "noise", "curvature",
        "ramp", "glide")]
    files += [f"superdj/onset_{name}.py" for name in (
        "burst", "inspection", "polarity", "timbre", "spatial", "sweep_model", "noise_edge", "step", "empty", "precursor",
        "decay", "profile", "harmonic", "bass_profile", "broadband", "low_body", "projection")]
    files += [f"superdj/pulse_{name}.py" for name in (
        "candidates", "map", "delay", "joint", "native_edge", "spatial", "spectral")]
    files += ["superdj/audio.py", "superdj/review_events.py", "superdj/review_percussion.py",
              "tools/review_local_separator.py", "tools/benchmark_separated_onsets.py",
              "tools/benchmark_source_pulses.py", "tools/pulse_test_signals.py"]
    sig = hashlib.sha256()
    for name in sorted(files):
        data = (ROOT/name).read_bytes().replace(b"\r\n", b"\n")
        sig.update(name.encode("ascii")+b"\x00"+hashlib.sha256(data).digest())
    return sig.hexdigest()


def _change_time(row, sign):
    return [v+sign*row["guide"] if key in TIMES and v is not None else v
            for key, v in ((k, row[k]) for k in COLUMNS)]


def compact(measured, group):
    if measured["rate"] != RATE or type(measured["live"]) is not bool:
        raise ValueError("Invalid benchmark settings")
    if not _digest(measured.get("selector")):
        raise ValueError("Missing detector fingerprint from the measurement")
    src = measured["groups"][group]
    if src["bank"] != BANKS[group][1]:
        raise ValueError("Incompatible panel")
    scenes = []
    for record in src["scenes"]:
        scenes.append([record["scene"], record["meter"], record["tones"],
                       record["stereo"], record["drums"],
                       [_change_time(r, -1) for r in record["rows"]]])
    packed = dict(schema=SCHEMA, rate=RATE, panel=group, bank=src["bank"],
                  live=measured["live"], selector=measured["selector"], scenes=scenes,
                  columns=list(COLUMNS))
    scores = rescore(packed)
    for name in ("total", "meters", "parts"):
        if scores[name] != src[name]:
            raise ValueError("Score is inconsistent with signed observations")
    return packed


def _digest(s):
    return isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s)


def _unpack(data, spec, old, live):
    scene, meter, tones, pcm, drum, rows = data
    if (scene != spec["id"] or meter != spec["config"]["meter"] or
            tones is not ("sha256" not in spec) or not _digest(pcm) or
            spec.get("mix", pcm) != pcm or not rows or len(rows) % (4*meter)):
        raise ValueError("Invalid clock or recording")
    if (live and (not _digest(drum) or spec.get("drums", drum) != drum)
            or not live and drum is not None):
        raise ValueError("Invalid drum layer identity")
    if old and (old["id"] != scene or len(rows) != len(old["rows"])):
        raise ValueError("Wrong baseline")
    stamps = []
    for i, values in enumerate(rows):
        v = dict(zip(COLUMNS, values, strict=True))
        if (v["slot"] != i or type(v["guide"]) is not int or v["guide"] < 0 or
                (stamps and v["guide"] <= stamps[-1]["guide"]) or
                not all(t is None or type(t) is int for t in (v[k] for k in TIMES))):
            raise ValueError("Wrong subdivision")
        row = dict(zip(COLUMNS, _change_time(v, 1), strict=True))
        if any(row[k] is not None and row[k] < 0 for k in TIMES):
            raise ValueError("Negative timestamp")
        if old:
            truth, kind, _, previous, _, quick = old["rows"][i]
            actual = row["kind"]
            if tones:
                actual = {-1: "rest", 0: "kick", 1: "bass", 2: "mid",
                          3: "broad", 4: "high"}.get(actual)
            if ((row["previous"], row["expected"], actual) != (previous, truth, kind)
                    or not live and (row["original"], row["quick"]) != (previous, quick)):
                raise ValueError("Initial choice or label changed")
        if row["evidence"] == "protected" and row["first"] != row["original"]:
            raise ValueError("Moved a protected time")
        if row["focus_method"]:
            if (row["evidence"] != "protected" or row["instrument"] is None
                    or row["first"] is None or row["first"] == row["instrument"]):
                raise ValueError("Incorrect companion")
        elif row["instrument"] != row["first"]:
            raise ValueError("Missing explanation for a different instrument")
        stamps.append(row)
    return dict(scene=scene, meter=meter, tones=tones, stereo=pcm, drums=drum, rows=stamps)


def rescore(packed):
    group = packed["panel"]
    if (packed.get("schema") != SCHEMA or packed["columns"] != list(COLUMNS)
            or packed["rate"] != RATE or packed["bank"] != BANKS[group][1]
            or type(packed["live"]) is not bool or not _digest(packed["selector"])
            or group != "archive" and not packed["live"]):
        raise ValueError("Incompatible evidence")
    cases = read_cases(group)
    old = read_bank() if group == "archive" else [None]*len(cases)
    scenes = [_unpack(v, spec, prior, packed["live"])
              for v, spec, prior in zip(packed["scenes"], cases, old, strict=True)]
    return dict(count=len(scenes), total=summarize(scenes),
                meters={str(m): summarize([s for s in scenes if s["meter"] == m])
                        for m in {s["meter"] for s in scenes}},
                parts=[summarize(scenes, i) for i in range(4)])


def read_json(path):
    raw = path.read_bytes()
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    return json.loads(raw.decode("utf-8-sig"))


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--from-report", choices=tuple(BANKS))
    parser.add_argument("--compare", type=Path,
                        help="Require a byte-independent match with a saved panel")
    args = parser.parse_args(argv)
    data = read_json(args.file)
    if args.from_report:
        data = compact(data, args.from_report)
    result = rescore(data)
    if args.compare and data != read_json(args.compare):
        raise ValueError("Different input, selector or signed measurement")
    print(json.dumps(data if args.from_report and not args.compare else result,
                     sort_keys=True, allow_nan=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
