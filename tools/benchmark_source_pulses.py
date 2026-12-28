"""Replay the source detector at known sample positions. No downloads or rendering."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from itertools import groupby
import json
from pathlib import Path
import subprocess

import numpy as np

from superdj.audio import _command
from superdj.history import content_hash
from superdj.resource_limits import limit_scope
from superdj.review_events import analyze_percussion
from tools.pulse_test_signals import inject, tones

BANK = Path(__file__).with_name("pulse-timing-v1.json")
BANK_SHA256 = "5eecaac1043871253c9bd8734b54cb409cc6aa48702733347fb10a69da2eeb6a"


def read_bank(path=BANK):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != BANK_SHA256:
        raise ValueError("The fixed timing reference changed")
    cases = json.loads(data)
    if len(cases) != 396 or len({c["truth"] for c in cases}) != len(cases):
        raise ValueError("Missing or repeated timing scene")
    return cases


def excerpt(source, ffmpeg):
    """Use a bounded decode from the beginning to preserve the resampler phase."""
    path = Path(source["path"]).expanduser().resolve(strict=True)
    start = source["start"]
    if (type(start) is not int or start < 0 or not path.is_file()
            or content_hash(path) != source["sha256"]):
        raise ValueError("Local source identity or start changed")
    # Keep only the selected 12 s. The exact injected mixture and layer are
    # checked again before the detector sees any input.
    cmd = _command(path, 48000, 2, ffmpeg)
    cmd += ["-af", f"aresample=48000,atrim=start_sample={start}:end_sample={start+576000}", "pipe:1"]
    raw = subprocess.check_output(cmd, timeout=180, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return np.frombuffer(raw, dtype="<f4").reshape(-1, 2)


def pcm_digest(pcm):
    return hashlib.sha256(np.ascontiguousarray(pcm, dtype="<f4")).hexdigest()


def fixture(case, background=None):
    if "bed" in case:
        if background is None:
            raise ValueError("A local stereo excerpt is required")
        mix, layer, grid, labels = inject(background, **case["config"])
        if (pcm_digest(mix), pcm_digest(layer)) != (case["mixture"], case["reference"]):
            raise ValueError(f"{case['id']} input PCM differs from the frozen pair")
    else:
        mix, layer, grid, labels = tones(**case["config"])
    payload = json.dumps(labels, allow_nan=False, separators=(",", ":")).encode("ascii")
    if hashlib.sha256(payload).hexdigest() != case["truth"]:
        raise ValueError(f"{case['id']} changed the reference frames")
    return mix, layer, grid, labels


def compare(case, labels, rows):
    """Score only the returned primary event, without a nearest-label rescue."""
    rate = case["config"].get("rate", 48000)
    measured = []
    for label, row, old in zip(labels, rows, case["residuals"], strict=True):
        index, guide, expected, _ = label
        if row["slot"] != index or row["guide"] != guide:
            raise ValueError("Position changed during analysis")
        frame = row.get("frame")
        if frame is not None and (isinstance(frame, (bool, np.bool_)) or
                                  not isinstance(frame, (int, np.integer))):
            raise ValueError("A detection must have an integer sample index")
        frame = None if frame is None else int(frame)
        if expected is None:
            result = "quiet" if frame is None else "extra"
            error = None
        elif frame is None:
            result, error = "miss", None
        else:
            error = frame - expected
            if abs(error) * 4000 > rate:
                result = "outside"
            elif abs(error) > abs(old):
                result = "worse"
            elif abs(error) < abs(old):
                result = "better"
            elif error != old:
                result = "opposite"
            else:
                result = "same"
        measured.append(dict(case=case["id"], slot=index, rate=rate,
                             expected=expected, observed=frame, previous_error=old,
                             error=error, result=result))
    return measured


def run_case(case, background=None):
    mix, layer, grid, labels = fixture(case, background)
    meta = case["config"]
    rows = analyze_percussion(mix, layer, grid, meta.get("rate", 48000),
                              beats_per_bar=meta["meter"])
    return compare(case, labels, rows)


def replay(cases, sources=None, ffmpeg=None):
    key = lambda case: case.get("bed", "")
    for bed, batch in groupby(sorted(cases, key=key), key=key):
        if bed and (not sources or bed not in sources):
            raise ValueError(f"Missing private source {bed}")
        pcm = excerpt(sources[bed], ffmpeg) if bed else None
        for case in batch:
            yield from run_case(case, pcm)


def summarize(rows):
    counts = Counter(v["result"] for v in rows)
    attacks = sum(v["expected"] is not None for v in rows)
    within = sum(v["error"] is not None and abs(v["error"])*4000 <= v["rate"] for v in rows)
    return dict(positions=len(rows), attacks=attacks, within_250us=within,
                same_sample=sum(v["error"] == 0 for v in rows),
                without_attack=len(rows)-attacks, statuses=dict(sorted(counts.items())),
                passed=bool(rows) and within == attacks and not any(
                    counts[k] for k in ("extra", "worse", "opposite", "outside", "miss")))


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["tones", "beds", "all"], default="tones")
    parser.add_argument("--sources", type=Path, help="Local b01..b26 source manifest for beds")
    parser.add_argument("--ffmpeg")
    parser.add_argument("--case", help="Limit review to one exact case ID in this suite")
    parser.add_argument("--details", action="store_true", help="Include every position")
    args = parser.parse_args(argv)
    if args.suite != "tones" and args.sources is None:
        parser.error("The beds require a private --sources file")
    cases = [c for c in read_bank()
             if (args.suite == "all" or ("bed" in c) == (args.suite == "beds"))
             and (args.case is None or c["id"] == args.case)]
    if not cases:
        parser.error("No such case in this suite")
    sources = json.loads(args.sources.read_text("utf-8-sig")) if args.sources else None
    with limit_scope(native=True):
        rows = list(replay(cases, sources, args.ffmpeg))
    result = summarize(rows)
    result["cases"] = len(cases)
    result["reference"] = BANK_SHA256
    result["parts"] = [summarize([r for r in rows if r["slot"] % 4 == q]) for q in range(4)]
    result["positions_reviewed"] = [r for r in rows if args.details or r["result"] not in ("same", "quiet")]
    print(json.dumps(result, sort_keys=True))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(run())
