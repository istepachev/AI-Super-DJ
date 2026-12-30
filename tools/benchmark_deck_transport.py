"""Audit signed, single-deck transport measurements or replay the exact trials.

A private JSON map from prepared PCM digests to local lossless sources and
unmastered decks enables live measurement. The default scores only the ledger.
Neither mode writes audio. Only rows with independently observed percussion,
a native target and no prior locks are nominated. Rechecks use the full deck.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from superdj.resource_limits import limit_scope
from tools.review_deck_transport import read_pair, verify


BASE = "f6f8e5adb84187c1f2869bb37cb74e95a962ee5594d77c913f999bcec683a33f"
TRIALS = "551b1a7c025dfc7b1d1f97560f670034e17b367f53537025b11488860c120255"
METHODS = {"translation": "translate", "native": "native", "combined": "combined"}


def _load(name, expected):
    data = Path(__file__).with_name(name).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Changed deck measurements in {name}")
    return json.loads(data)


def cases():
    prior = _load("pulse-stereo-transfers-v1.json", BASE)
    data = _load("pulse-transfer-trials-v1.json", TRIALS)
    if (data["schema"] != "guarded-stereo-trials-v1" or data["baseline_sha"] != BASE
            or data["cleared"] or data["scope"] != "deck_only" or data["index_origin"] != 1):
        raise ValueError("Invalid trial ledger")
    return prior["lanes"], data["lanes"]


def _requests(lane):
    guard, groups, due = [], [], 0
    for slot, source, before, goal, intent, locked, kind, event, extra, manual in lane["points"]:
        if locked or manual:
            guard.append(slot-1)
            continue
        if abs(before-goal)*4000 <= lane["rate"]:
            continue
        due += 1
        if kind == "drums" and event is not None:
            if intent != "native" or source != goal:
                raise ValueError("Unexpected independent target")
            groups.append(dict(index=slot-1, marks=[event, *extra]))
    return sorted(guard), sorted(groups, key=lambda x: x["index"]), due


def _check_clock(lane, trial, guard, groups):
    clock = trial["clock"]
    encoded = json.dumps(clock, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if (trial["intent"] != lane["signature"] or trial["source"] != clock["source_pcm"]
            or trial["deck"] != clock["deck_pcm"] or clock["rate"] != lane["rate"]
            or clock["schema"] != "interior-clock-v1" or clock["groups"] != groups
            or clock["protected"] != guard or trial["requests"] != [w["index"] for w in groups]
            or hashlib.sha256(encoded).hexdigest() != trial["clock_sha"]):
        raise ValueError("Changed source, target or guard")
    for field in ("source_frames", "deck_frames"):
        ticks = clock[field]
        if (len(ticks) != lane["count"]-1 or not ticks or ticks[0] < 0
                or any(type(i) is not int for i in ticks)
                or any(b-a < .060*lane["rate"] for a, b in zip(ticks, ticks[1:]))
                or field == "deck_frames" and ticks[-1] >= lane["samples"]):
            raise ValueError("Altered deck clock")


def _trial(lane, trial, key, groups):
    entry = trial[key]
    by_slot = {p[0]: p for p in lane["points"]}
    marks = {p["index"]: sorted(set(p["marks"])) for p in groups}
    choices, refused = entry["decisions"], entry["refused"]
    if sorted(x["index"] for x in choices+refused) != sorted(marks):
        raise ValueError("Missing or repeated decision")
    if (len(entry["joins"]) != 2*len(choices)
            or not all(v["quality"]["passed"] for v in entry["joins"])
            or abs(entry["gain"]) > .1 or entry["guard_samples"] != round(.033*lane["rate"])
            or bool(choices) != (entry["pcm"] != trial["deck"])):
        raise ValueError("Invalid joins, level or neighbourhood")
    changes = {}
    for pick in choices:
        i = pick["index"]
        slot = i+1
        _, phase, prior, goal = by_slot[slot][:4]
        if (pick["marks"] != marks[i] or pick["phase"] != phase
                or pick["output_phase"] != prior or pick["shift"] != prior-goal):
            raise ValueError("Changed source onset, companion or phase")
        changes[slot] = [slot, phase, prior, phase]
    if (sorted(entry["moved"]) != sorted(changes.values()) or
            not all(item in entry["moved"] for item in trial["previous_moves"][key])):
        raise ValueError("Unverified transfer or lost correction")
    return changes


def _live(lane, trial, paths):
    clock = trial["clock"]
    raw, deck, rate = read_pair(Path(paths[trial["source"]]), Path(paths[trial["deck"]]), clock)
    for name, method in METHODS.items():
        out, report = verify(raw, deck, rate, clock, method=method)
        result = trial[name]
        if (report["candidate_pcm"] != result["pcm"] or report["refused"] != result["refused"]
                or [x["index"] for x in report["transferred"]] != [
                    x["index"] for x in result["decisions"]]):
            raise ValueError("Replay differs from signed transfer")
        observations = report.get("verified", report["original"])
        changed = {x[0]: x[-1] for x in result["moved"]}
        before = {x[0]: x[1:3] for x in lane["points"]}
        found = {}
        for i, t in enumerate(clock["deck_frames"]):
            row = observations[i]
            if i+1 not in changed:
                m = result["guard_samples"]
                if report["original"][i] != row or not np.array_equal(
                        deck[t-m:t+m], out[t-m:t+m]):
                    raise ValueError("Neighbour changed")
            if row["offset"] is not None and "source_front" in row:
                found[i+1] = [row["source_front"]-clock["source_frames"][i], row["offset"]]
        expected = {i: [p, changed.get(i, q)] for i, (p, q) in before.items()}
        if found != expected:
            raise ValueError("Repeated measurements disagree")


def score(lanes, trials, paths=None):
    results = {key: Counter() for key in ["baseline", *METHODS]}
    counts = Counter()
    iterator = iter(trials)
    for lane in lanes:
        guard, groups, due = _requests(lane)
        changed = {k: {} for k in results}
        if due:
            row = next(iterator, None)
            if row is None or any(row[k] != lane[k] for k in ("sequence", "side")):
                raise ValueError("Missing trial deck")
            _check_clock(lane, row, guard, groups)
            counts.update(decks=1, eligible=len(groups), unassigned=due-len(groups),
                          checked_slots=lane["count"]-1)
            for name in METHODS:
                changed[name] = _trial(lane, row, name, groups)
            first = row["translation"]["decisions"]
            if row["combined"]["decisions"][:len(first)] != first:
                raise ValueError("Combined pass lost a prior solution")
            if paths is not None:
                _live(lane, row, paths)
        for p in lane["points"]:
            slot, _, old, goal = p[:4]
            rate = lane["rate"]
            counts["observed"] += 1
            if slot-1 in guard and abs(old-goal)*4000 > rate:
                counts["protected"] += 1
            for key, totals in results.items():
                after = changed[key].get(slot, [old])[-1]
                err = abs(after-goal)
                totals.update(moved=int(after != old), exact=int(err == 0),
                              within_250us=int(err*4000 <= rate), over_3ms=int(err*1000 > 3*rate))
    if next(iterator, None) is not None:
        raise ValueError("Unmatched trial deck")
    return dict(counts=counts, methods=results, live=paths is not None, cleared=False)


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path)
    args = parser.parse_args(argv)
    paths = json.loads(args.paths.read_text("utf-8-sig")) if args.paths else None
    if paths is not None:
        with limit_scope(native=True):
            result = score(*cases(), paths=paths)
    else:
        result = score(*cases())
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
