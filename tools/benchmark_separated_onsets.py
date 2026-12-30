"""Evaluate acoustic first-listen proposals without giving labels to the detector.

The archived mode re-measures stereo but uses frozen drum decisions. Live
mode also re-separates the mixtures. A private JSON object maps each source
SHA-256 to a licensed local path. No music or filenames in the result.
The instrument locator is evaluated separately and never replaces an original
judgment. Each metric scores one label-blind selection per position.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from superdj.attack_refinement import audition
from superdj.pulse_candidates import listen_first
from superdj.resource_limits import limit_scope, load_settings
from superdj.storage_budget import workstation_policy
from tools.benchmark_pulse_choice import read_bank
from tools.benchmark_source_pulses import excerpt, pcm_digest
from tools.pulse_test_signals import inject, tones


RATE = 48000
BANKS = {
    "archive": ("pulse-separated-v1.json", "3aa0ce4d70e3eee4ae7c72cac29af121b9c7ed3009b48b5fe0c76d071da15d29"),
    "holdout": ("pulse-holdout-v2.json", "63b00a4cfbf3ba5f5c4be55c761d8ac0bf4d0df58a6dcdcef1a0cfb0ff21320b"),
    "blind": ("pulse-holdout-v3.json", "8995cfa806b11da6fb515d28d6c9c06f95d73c1c28b60bcd1c0b94860e20a7bd"),
    "challenge": ("pulse-holdout-v4.json", "c1f45fe284ed839c82169ea73b834fbe4fb51a72d7786c084537d91bad109cf0"),
    "replication": ("pulse-holdout-v5.json", "7ed1d7396f9b3cea76cde59b6917d2def2b377a2eaf7918c1c61f5b49f0b9f1d"),
}


def read_cases(name):
    file, digest = BANKS[name]
    data = Path(__file__).with_name(file).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Changed benchmark input")
    return json.loads(data)


def fixture(spec, paths, ffmpeg):
    if "sha256" in spec:
        key = spec["sha256"]
        if key not in paths:
            raise ValueError(f"Local source missing for {spec['id']}")
        bed = excerpt(dict(path=paths[key], start=spec["start"], sha256=key), ffmpeg)
        stereo, _, grid, labels = inject(bed, **spec["config"])
    else:
        stereo, _, grid, labels = tones(**spec["config"])
    if "mix" in spec and pcm_digest(stereo) != spec["mix"]:
        raise ValueError("Changed stereo mixture "+spec["id"])
    return stereo, grid, labels


def _live(stereo, grid, meter, devices):
    from superdj.review_events import analyze_percussion
    from superdj.pulse_map import _observations
    from tools.review_local_separator import isolate_for_review
    layer = isolate_for_review(stereo, devices)
    rows = analyze_percussion(stereo, layer, grid, RATE, beats_per_bar=meter)
    raw, detected = _observations(stereo, layer, grid, RATE, meter)
    quick = [v or dict(slot=i, guide=int(grid[i]), reason="unconfirmed",
                       secondary_onsets=raw[i].get("secondary_onsets", []))
             for i, v in enumerate(detected)]
    return layer, rows, quick


def _error(mark, label):
    return None if mark is None or label is None else int(mark-label)


def _hit(error):
    return error is not None and abs(error)*4000 <= RATE


def _change(old, new, truth, quiet):
    if old == new:
        return "same"
    if truth is None:
        return "extra" if quiet and new is not None else "review"
    if new is None:
        return "lost"
    if old is None:
        return "found" if _hit(new-truth) else "unresolved"
    if abs(new-truth) < abs(old-truth):
        return "closer"
    return "opposite" if abs(new-truth) == abs(old-truth) else "worse"


def measure(spec, paths, ffmpeg, previous=None, devices=None):
    if devices is None and not previous:
        raise ValueError("The new holdout requires actual drum separation")
    stereo, grid, labels = fixture(spec, paths, ffmpeg)
    meter = spec["config"]["meter"]
    if previous:
        if (previous["id"] != spec["id"] or previous["meter"] != meter
                or len(previous["rows"]) != len(grid)
                or [p[0] for p in previous["rows"]] != [p[2] for p in labels]):
            raise ValueError("Incompatible reference")
    if devices is not None:
        layer, rows, quick = _live(stereo, grid, meter, devices)
        if "drums" in spec and pcm_digest(layer) != spec["drums"]:
            raise ValueError("Changed isolated analysis "+spec["id"])
    else:
        layer = None
        rows = [v[2] for v in previous["rows"]]
        quick = [v[4] for v in previous["rows"]]
    cells = audition(stereo, grid, rows, RATE, drums=layer)
    slots = []
    for i, (row, fast, cell, label) in enumerate(zip(rows, quick, cells, labels, strict=True)):
        if cell["slot"] != i or fast["slot"] != i or int(label[1]) != int(grid[i]):
            raise ValueError("Wrong subdivision")
        truth = label[2]
        new, old = cell["first"], cell["original"]
        early = listen_first(fast, RATE)
        if old != listen_first(row, RATE):
            raise ValueError("Baseline changed during inspection")
        if previous:
            archived = previous["rows"][i]
            if devices is None and (old, early) != (archived[3], archived[5]):
                raise ValueError("Frozen decisions differ")
        quiet = "sha256" not in spec
        instrument = cell.get("secondary_review", {})
        focus = instrument.get("frame", new)
        slots.append(dict(slot=i, expected=truth, kind=label[3],
                          guide=int(grid[i]), original=old, first=new, quick=early,
                          previous=previous["rows"][i][3] if previous else old,
                          raw_primary=row.get("frame"), reason=row["reason"],
                          evidence=cell["status"], method=cell.get("proposal", {}).get("method"),
                          change=_change(old, new, truth, quiet), instrument=focus,
                          focus_method=instrument.get("methods", []),
                          focus_change=_change(new, focus, truth, quiet)))
    return dict(scene=spec["id"], meter=meter, tones="sha256" not in spec, rows=slots,
                stereo=pcm_digest(stereo), drums=pcm_digest(layer) if layer is not None else None)


def summarize(scenes, division=None):
    rows = [(s["tones"], p) for s in scenes for p in s["rows"]
            if division is None or p["slot"] % 4 == division]
    positive = [p for _, p in rows if p["expected"] is not None]
    quiet = [p for tone, p in rows if tone and p["expected"] is None]
    background = [p for tone, p in rows if not tone and p["expected"] is None]

    def score(key):
        errors = [_error(p[key], p["expected"]) for p in positive]
        return dict(within_250us=sum(map(_hit, errors)), same_sample=errors.count(0),
                    missing=errors.count(None), extras=sum(p[key] is not None for p in quiet),
                    ambient_marks=sum(p[key] is not None for p in background))

    def changes(base, new):
        shifts = Counter(_change(p[base], p[new], p["expected"], tone) for tone, p in rows)
        return dict(counts=dict(sorted(shifts.items())),
                    gained=sum(_hit(_error(p[new], p["expected"])) and
                               not _hit(_error(p[base], p["expected"])) for p in positive),
                    lost=sum(_hit(_error(p[base], p["expected"])) and
                             not _hit(_error(p[new], p["expected"])) for p in positive),
                    preserved=bool(positive) and not sum(shifts[c] for c in (
                        "extra", "lost", "worse", "opposite", "unresolved")))

    return dict(positions=len(rows), attacks=len(positive), quiet=len(quiet), ambient=len(background),
                methods={key: score(key) for key in ("raw_primary", "previous", "original", "quick", "first", "instrument")},
                evidence=dict(Counter(p["evidence"] for _, p in rows)),
                source_review=changes("original", "first"),
                first_to_focus=changes("first", "instrument"),
                old_to_focus=changes("original", "instrument"),
                old_to_live=changes("previous", "original"))


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=(*BANKS, "development", "all"), default="archive")
    parser.add_argument("--live", action="store_true", help="Run the real local separator")
    parser.add_argument("--sources", type=Path)
    parser.add_argument("--case", help="One exact case ID")
    parser.add_argument("--ffmpeg")
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args(argv)
    if args.suite != "archive" and not args.live:
        parser.error("Use --live with independent holdout sources")
    policy = workstation_policy()
    devices = policy.get("gpu_devices") if args.live else None
    if args.live and (not devices or not load_settings().enabled):
        parser.error("Configure a local separator device and resource limits")
    paths = json.loads(args.sources.read_text("utf-8-sig")) if args.sources else {}
    runtime = args.ffmpeg or policy.get("ffmpeg", "ffmpeg")
    reference = {panel["id"]: panel for panel in read_bank()}
    from tools.separated_evidence import build_id
    signature = build_id()
    reports = {}
    ok = True
    selected = {"development": ("archive", "holdout"), "all": tuple(BANKS)}
    with limit_scope(native=True):
        for suite in selected.get(args.suite, (args.suite,)):
            scenes = []
            for spec in read_cases(suite):
                key = spec["id"]
                if args.case and args.case != key:
                    continue
                print("Measuring", key, file=sys.stderr, flush=True)
                previous = reference[key] if suite == "archive" else None
                scenes.append(measure(spec, paths, runtime, previous, devices))
            if not scenes:
                continue
            score = summarize(scenes)
            ok &= (score["source_review"]["preserved"] and score["old_to_live"]["preserved"]
                   and score["first_to_focus"]["preserved"] and score["old_to_focus"]["preserved"]
                   and score["methods"]["first"]["extras"] == 0
                   and score["methods"]["instrument"]["extras"] == 0)
            reports[suite] = dict(total=score, count=len(scenes), bank=BANKS[suite][1],
                                  parts=[summarize(scenes, n) for n in range(4)],
                                  meters={m: summarize([s for s in scenes if s["meter"] == m])
                                          for m in {s["meter"] for s in scenes}},
                                  scenes=scenes if args.details else [])
    if not reports:
        parser.error("No such case")
    if signature != build_id():
        raise ValueError("Detector changed during measurement")
    print(json.dumps(dict(live=args.live, rate=RATE, groups=reports, preserved=ok, selector=signature),
                     sort_keys=True, allow_nan=False, default=lambda n: n.item()))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(run())
