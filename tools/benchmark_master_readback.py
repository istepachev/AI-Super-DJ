"""Audit signed, post-master measurements with every missing observation intact.

By default, score the measurements alone. For --paths give a private JSON
map from the file digest of each complete master and the decoded float32
PCM digests of the prepared sources and decks to their local filenames.
No music or file paths are part of the regression fixture.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import soundfile as sf

from superdj.attack_readback import audit, measure
from superdj.resource_limits import limit_scope
from superdj.resources import memory_policy
from superdj.source_deck_fronts import _match
from tools.benchmark_deck_transport import BASE, cases
from tools.review_deck_transport import pcm_id
from tools.review_master_attacks import read_inputs

PROOF = "4c439b192fbb64344939e95eb3e2e7793a6ebec551be4f7d623901a39da9628b"
MATCHED = {"direct", "masked", "masked_bands"}
REFUSED = {"insufficient", "indistinguishable", "edge", "conflict"}


def _id(name):
    if not isinstance(name, str) or not re.fullmatch("[0-9a-f]{64}", name):
        raise ValueError("Invalid measurement identity")
    return name


def read_bank():
    raw = gzip.decompress(Path(__file__).with_name("pulse-master-readback-v1.json.gz").read_bytes())
    if hashlib.sha256(raw).hexdigest() != PROOF:
        raise ValueError("Changed master measurement archive")
    proof = json.loads(raw)
    if (proof["schema"] != "signed-master-readback-v1" or proof["baseline"] != BASE
            or proof["cleared"] or len(proof["pipeline"]) != 4):
        raise ValueError("Incompatible readback report")
    for identity in proof["pipeline"]:
        _id(identity)
    return proof["pairs"]


def _bounds(status, interval, rate):
    if status in REFUSED and interval is None:
        return []
    if (status not in MATCHED or not isinstance(interval, list) or len(interval) != 2 or
            any(type(n) is not int for n in interval) or interval[1] < interval[0] or
            (interval[1]-interval[0])*4000 > rate):
        raise ValueError("Invalid or missing signed range")
    return interval


def verified_span(study, rate):
    """Require the original search, every perturbation and both true nulls."""
    base = study["estimate"]
    if base["advisory_only"] is not True or study["advisory_only"] is not True:
        raise ValueError("Readback must stay advisory")
    values = list(_bounds(base["status"], base["range"], rate))
    shifts = [round(rate*d) for d in (-.010375, .010375, -.0005, .0005)]
    for expected, (delta, status, interval) in zip(shifts, study["trials"], strict=True):
        if type(delta) is not int or expected != delta:
            raise ValueError("Changed guide challenge")
        values.extend(_bounds(status, interval, rate))
    nulls = study["negatives"]
    if len(nulls) != (0 if base["status"] == "edge" else 2):
        raise ValueError("Missing opponent-only recordings")
    alarms = sum(bool(_bounds(*p, rate)) for p in nulls)
    stable = len(values) == 10 and (max(values)-min(values))*4000 <= rate and not alarms
    span = [min(values), max(values)] if stable else None
    if study["stable_range"] != span:
        raise ValueError("Unwarranted stability verdict")
    return span, alarms


def _basic(observation, rate):
    probes, actual = observation
    if len(probes) != 3:
        raise ValueError("Missing unfiltered search")
    lags = []
    for lag, value, gap, flag in probes:
        if (type(lag) is not int or not np.isfinite([value, gap]).all()
                or flag is not (value >= .65 and gap >= .08 and abs(lag) < round(.017*rate))):
            raise ValueError("Invalid comparison without interference estimation")
        if flag:
            lags.append(lag)
    available = len(lags) >= 2 and (max(lags)-min(lags))*4000 <= rate
    if actual != ([min(lags), max(lags)] if available else None):
        raise ValueError("Changed single-pass measurement")
    return available


def _meaning(study):
    """Ignore insignificant floating-point differences, never sample deltas."""
    base = study["estimate"]
    return (base["range"], base["status"], study["trials"], study["negatives"],
            study["stable_range"])


def _paths(pair, side, rate, files):
    track = pair["lanes"][side]
    opponent = pair["lanes"]["b" if side == "a" else "a"]
    ids = [track["source"], track["deck"], opponent["deck"], pair["file"]]
    paths = [Path(files[_id(key)]) for key in ids]
    clock = dict(schema="master-attack-clock-v1", rate=rate, master_start=pair["start"],
                 frames=pair["frames"], source_pcm=ids[0], deck_pcm=ids[1], other_pcm=ids[2],
                 mix_pcm=pair["pcm"], points=[[r["slot"], r["source"], r["target"]]
                                             for r in track["records"]])
    source, deck, other, mix = read_inputs(paths, clock)
    if (len(source) != track["raw_length"]
            or [pcm_id(x) for x in (source, deck, other)] != ids[:3]
            or not np.isfinite(mix).all() or np.any(abs(mix) > 1)):
        raise ValueError("Different source or stereo samples")
    words = np.rint(mix.astype(np.float64)*2**31).astype("<i4")
    if np.any(words & 255) or hashlib.sha256(words).hexdigest() != pair["pcm"]:
        raise ValueError("Wrong 24-bit interval in master")
    return source, deck, other, mix


def check_master(pair, rate, path):
    """Check even a pair for which no isolated transient was measurable."""
    with sf.SoundFile(path) as stream:
        n = pair["frames"]
        if (stream.samplerate != rate or stream.subtype != "PCM_24" or stream.channels != 2 or
                n <= 0 or n*8 > memory_policy()["buffer_budget_bytes"]):
            raise ValueError("Expected bounded 24-bit stereo excerpt")
        stream.seek(pair["start"])
        words = stream.read(n, dtype="int32")
        if (len(words) != n or np.any(words & 255) or
                hashlib.sha256(words.astype("<i4", copy=False)).hexdigest() != pair["pcm"]):
            raise ValueError("Unexpected decoded master samples")


def _live(inputs, row, rate):
    source, deck, other, mix = inputs
    at, target = row["source"], row["target"]
    for field, wave in (("isolated", deck), ("raw_mix", mix)):
        for probe, length in zip(row[field][0], (.003, .005, .009), strict=True):
            left, right, radius, gap = [round(rate*d) for d in (.0007, length, .017, .00045)]
            x = np.diff(source[at-left-1:at+right].astype(float), axis=0)
            y = np.diff(wave[target-left-radius-1:target+right+radius].astype(float), axis=0)
            pos, value, rival = _match(y, x, gap)
            lag = int(pos)-radius
            valid = bool(value >= .65 and value-rival >= .08 and abs(lag) < radius)
            if lag != probe[0] or valid != probe[3]:
                raise ValueError("A baseline search changed")
    test = audit(source, mix, other, at, target, rate)
    if _meaning(test) != _meaning(row["study"]):
        raise ValueError("A signed search result or a rejection changed")
    if not test["stable_range"]:
        reference = measure(deck, mix, other, target, target, rate)
        if any(reference[key] != row["deck_reference"][key] for key in ("status", "range")):
            raise ValueError("Changed measurement against the isolated deck")


def _targets(lane, track):
    x, y = track["source_frames"], track["output_frames"]
    if (len(y) != lane["count"]+1 or len(x) != len(y) or y[0] != 0
            or y[-1] != lane["samples"] or x[0] < 0 or x[-1] > track["raw_length"]
            or any(type(n) is not int for n in x+y)
            or any(b <= a for col in (x, y) for a, b in zip(col, col[1:]))):
        raise ValueError("Invalid source or output clock")
    for p, r in zip(lane["points"], track["records"], strict=True):
        slot, original, measured, goal = p[:4]
        if (not 0 < slot < len(y)-1 or slot != r["slot"]
                or r["source"] != x[slot]+original or r["target"] != y[slot]+goal
                or not 0 <= r["target"] < lane["samples"]
                or not 0 <= r["source"] < track["raw_length"]):
            raise ValueError("Source observation or intended time changed")
        yield slot, measured-goal, r


def judge(row, reference, rate, count):
    """Assess one master observation without changing the prior deck time."""
    study = row["study"]
    span, alarms = verified_span(study, rate)
    count["checks"] += 1
    count["isolated"] += _basic(row["isolated"], rate)
    count["raw"] += _basic(row["raw_mix"], rate)
    count["nulls"] += len(study["negatives"])
    count["alarms"] += alarms
    count["shifted"] += sum(bool(r[-1]) for r in study["trials"])
    if span is None:
        count["unstable"] += 1
        fallback = row["deck_reference"]
        if fallback is None or not fallback["advisory_only"]:
            raise ValueError("Missing deck-only diagnostic")
        count["deck_reference"] += int(bool(_bounds(fallback["status"], fallback["range"], rate)))
        return "unresolved"
    if row["deck_reference"] is not None:
        raise ValueError("Secondary reference cannot supply the source measurement")
    count[study["estimate"]["status"]] += 1
    count["stable"] += 1
    magnitude = max(map(abs, span))
    count["within_250us"] += magnitude*4000 <= rate
    count["over_3ms"] += magnitude*1000 > 3*rate
    count["exact"] += not magnitude
    if max(abs(k-reference) for k in span)*4000 > rate:
        count["different_from_deck"] += 1
        return "different"
    return "late_or_early" if magnitude*4000 > rate else "within"


def score(pairs, lanes, *, paths=None, details=False):
    overall, part, flags = Counter(), [Counter() for _ in range(4)], []
    iterator = iter(lanes)
    end, file_id, seen = 0, None, set()
    for i, pair in enumerate(pairs, 1):
        if file_id != pair["file"]:
            file_id = _id(pair["file"])
            if file_id in seen:
                raise ValueError("File order changed")
            seen.add(file_id)
            end = 0
            if paths is not None:
                with Path(paths[file_id]).open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != file_id:
                        raise ValueError("Master file changed")
        if (pair["sequence"] != i or type(pair["start"]) is not int or pair["start"] < end
                or set(pair["lanes"]) != {"a", "b"}
                or pair["lanes"]["a"]["output_frames"] != pair["lanes"]["b"]["output_frames"]):
            raise ValueError("Duplicate, overlapping or missing measurement")
        end = pair["start"]+pair["frames"]
        _id(pair["pcm"])
        _id(pair["model"])
        touched = False
        for side in "ab":
            lane, track = next(iterator, None), pair["lanes"][side]
            if (not lane or (i, side, pair["signature"], pair["frames"]) !=
                    (lane["sequence"], lane["side"], lane["signature"], lane["samples"])):
                raise ValueError("Prior deck and master sequence do not match")
            for key in ("source", "deck"):
                _id(track[key])
            rate = lane["rate"]
            inputs = None
            if paths is not None and track["records"]:
                inputs = _paths(pair, side, rate, paths)
            for slot, reference, row in _targets(lane, track):
                touched = True
                if inputs is not None:
                    _live(inputs, row, rate)
                status = judge(row, reference, rate, part[slot % 4])
                if details and status != "within":
                    flags.append([i, side, slot, status, reference, row["study"]["stable_range"]])
            del inputs
        if not touched:
            overall["no_measured_front"] += 1
            if paths is not None:
                check_master(pair, rate, paths[file_id])
    if next(iterator, None) is not None or not pairs:
        raise ValueError("Missing transition")
    for group in part:
        overall.update(group)
    return dict(pairs=len(pairs), files=len(seen), counts=dict(overall),
                by_division=[dict(p) for p in part], flags=flags, live=paths is not None,
                scope="signed source vs master, not listening clearance", cleared=False)


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path)
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args(argv)
    paths = json.loads(args.paths.read_text("utf-8-sig")) if args.paths else None
    with limit_scope(native=True):
        result = score(read_bank(), cases()[0], paths=paths, details=args.details)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    count = result["counts"]
    return int(bool(count["alarms"] or count["unstable"] or count.get("different_from_deck")
                    or count["checks"] != count["within_250us"]))


if __name__ == "__main__":
    raise SystemExit(run())
