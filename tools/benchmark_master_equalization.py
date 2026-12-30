"""Audit previously unresolved or displaced reads with three-band cancellation.

The original master bank determines all clocks and the matched controls.
Use --paths with the same private map as benchmark_master_readback to repeat
the measurements directly on authorized local audio.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from superdj.onset_sum import recheck_sum
from superdj.resource_limits import limit_scope
from tools.benchmark_master_readback import MATCHED, PROOF, REFUSED, _id, _paths, read_bank


RATE = 44100
FINGERPRINT = "8a3fe7417e06a6ac4189cbaa215f5855bb5d7c55ae289e53f1eea8ec41676c59"
METHODS = MATCHED | {"equalized", "equalized_bands"}


def read_evidence():
    packed = Path(__file__).with_name("pulse-master-equalization-v1.json.gz").read_bytes()
    blob = gzip.decompress(packed)
    if hashlib.sha256(blob).hexdigest() != FINGERPRINT:
        raise ValueError("Changed equalization evidence")
    data = json.loads(blob)
    if (data["schema"] != "master-equalization-v1" or data["baseline"] != PROOF or
            data["rate"] != RATE or data["cleared"] is not False):
        raise ValueError("Different input")
    return data["records"]


def selected(records):
    """Include every failure and up to four controls per affected side."""
    missing, late, others = [], [], []
    for r in records:
        span = r["study"]["stable_range"]
        if span is None:
            missing.append(r)
        elif max(map(abs, span))*4000 > RATE:
            late.append(r)
        else:
            others.append(r)
    if missing or late:
        yield from missing
        yield from late
        yield from others[:2]
        yield from (row for row in others[-2:] if row not in others[:2])


def _interval(kind, span):
    if kind in REFUSED and span is None:
        return
    if (kind not in METHODS or not isinstance(span, list) or len(span) != 2 or
            not all(type(v) is int for v in span) or not 0 <= (span[1]-span[0])*4000 <= RATE):
        raise ValueError("Implausible signed sample range")
    return span


def verified(proof):
    if proof["advisory_only"] is not True:
        raise ValueError("Readback is advisory")
    expected = [round(s*RATE) for s in (0., -.010375, .010375, -.0005, .0005)]
    bounds = []
    for shift, view in zip(expected, proof["observations"], strict=True):
        probe = view["probe"]
        span = _interval(probe["status"], probe["range"])
        corrected = [v+shift for v in span] if span else None
        if view["delta"] != shift or view["signed"] != corrected:
            raise ValueError("Relative offset differs from the original clock")
        if probe["status"].startswith("equalized"):
            models = probe["equalized"]
            if len(models) != 2:
                raise ValueError("Missing second envelope")
            for order, entry in enumerate(models, 1):
                model = entry["gains"]
                if not 0 <= model["remaining_power"] < 1:
                    raise ValueError("Cancellation does not describe the flanks")
                gains = np.asarray(model["gains"], dtype=float)
                if gains.shape != (order, 3) or not np.isfinite(gains).all():
                    raise ValueError("Incomplete frequency model")
                extent = round(.035*RATE)/round(.097*RATE)
                width = 0 if order == 1 else np.abs(gains[1])*extent
                if np.any(gains[0]-width < .01) or np.any(gains[0]+width > 2.):
                    raise ValueError("Inverting or excessive gain")
        bounds.extend(corrected or [])
    negatives = proof["negatives"]
    if len(negatives) != 4:
        raise ValueError("Missing negative control")
    alarms = sum(bool(_interval(kind, span)) for kind, span in negatives)
    result = None
    if not alarms and len(bounds) == 10 and (max(bounds)-min(bounds))*4000 <= RATE:
        result = [min(bounds), max(bounds)]
    if proof["stable_range"] != result:
        raise ValueError("Unverified read promoted")
    return result, alarms


def _check_audio(files, pair, side, row, digest, measured):
    source, deck, other, mix = files
    s, t = row["source"], row["target"]
    rad = min(round(.180*RATE), s, t, len(source)-s, len(deck)-t)
    block = np.stack([source[s-rad:s+rad], deck[t-rad:t+rad],
                      other[t-rad:t+rad], mix[t-rad:t+rad]]).astype("<f4")
    if hashlib.sha256(block).hexdigest() != digest:
        raise ValueError("Sample data differ for "+side+" from "+pair["pcm"])
    fresh = recheck_sum(source, mix, other, s, t, RATE)
    if (verified(fresh) != verified(measured) or fresh["negatives"] != measured["negatives"] or
            any((a["signed"], a["probe"]["status"]) != (b["signed"], b["probe"]["status"])
                for a, b in zip(fresh["observations"], measured["observations"], strict=True))):
        raise ValueError("Changed live evidence")


def score(bank, records, *, paths=None):
    seen, changes, counts = set(), [], Counter()
    for i, pair in enumerate(bank, 1):
        for side in "ab":
            inputs = None
            for row in selected(pair["lanes"][side]["records"]):
                key = str(i)+side+str(row["slot"])
                if key in seen or key not in records:
                    raise ValueError("Duplicate or omitted readback")
                seen.add(key)
                current = records[key]
                before = row["study"]["stable_range"]
                digest = _id(current["pcm"])
                after, alarms = verified(current["proof"])
                if current["baseline"] != before or current["read"] != after:
                    raise ValueError("Incorrect comparison")
                if paths is not None:
                    if inputs is None:
                        inputs = _paths(pair, side, RATE, paths)
                    _check_audio(inputs, pair, side, row, digest, current["proof"])
                counts["checked"] += 1
                counts["nulls"] += 4
                counts["alarms"] += alarms
                counts["previously_signed"] += before is not None
                if before != after:
                    changes.append([i, side, row["slot"], before, after])
                    counts["different"] += before is not None
                    counts["new"] += before is None
                if after is None:
                    counts["unresolved"] += 1
                    continue
                counts["within_250us"] += max(map(abs, after))*4000 <= RATE
                counts["late_or_early"] += max(map(abs, after))*4000 > RATE
                counts["exact"] += after == [0, 0]
            del inputs
    if not seen or set(records) != seen:
        raise ValueError("Unexpected readback clock")
    return dict(counts=dict(counts), changes=changes, live=paths is not None, cleared=False)


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path)
    args = parser.parse_args(argv)
    paths = json.loads(args.paths.read_text("utf-8-sig")) if args.paths else None
    with limit_scope(native=True):
        report = score(read_bank(), read_evidence(), paths=paths)
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    count = report["counts"]
    return int(any(count.get(k) for k in ("alarms", "different", "unresolved", "late_or_early")))


if __name__ == "__main__":
    raise SystemExit(run())
