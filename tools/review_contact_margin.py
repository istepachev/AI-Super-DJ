"""Audit an outer search after a missed source contact, with the cell fixed.

Results remain in a separate listening queue. The compact panel has no
per-veto snippets, so even an unchanged row is a shadow experiment only.
This script does not add candidates to a separated panel or an audio deck.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from superdj import onset_margin as margin
from superdj.resource_limits import limit_scope
from tools import review_contact_invariance as audit
from tools.benchmark_separated_onsets import RATE, fixture, read_cases, pcm_digest
from tools import separated_evidence as evidence

SCHEMA = "contact-outer-audit-v1"


def _signature(data):
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _manifest(panel, controls):
    audit.score(panel, controls)
    return dict(schema=SCHEMA, selector=panel["selector"], panel=panel["panel"],
                rate=RATE, inputs=[_signature(v) for v in (panel, controls)])


def _subjects(panel, controls):
    """Couple observations to the exact guide, stereo and preceding reading."""
    missing = {}
    for key, marks in controls["items"]:
        name, _, slot, _, _, _, _, _ = key
        missing[name, slot] = marks
    for spec, scene in zip(read_cases(panel["panel"]), panel["scenes"], strict=True):
        name = spec["id"]
        rows = [dict(zip(evidence.COLUMNS, v, strict=True)) for v in scene[-1]]
        for k, row in enumerate(rows):
            width = min(abs(row["guide"]-rows[i]["guide"])
                        for i in (k-1, k+1) if 0 <= i < len(rows))
            if (row["evidence"] == "unchanged" and
                    row["original"] == row["instrument"] == row["first"]):
                yield spec, scene[3], width, row, "shadow", 0
            for (kind, delta), mark in zip(audit.PROBES, missing.get((name, k), ())):
                if mark is None:
                    yield spec, scene[3], width, row, kind, delta


def _key(spec, row, kind, delta):
    return [spec["id"], row["slot"], kind, delta]


def _measure(x, guide, width, prior, kind, delta):
    if kind == "shadow":
        return margin.observe(x, guide, width, prior, RATE)
    records = []

    def collect(stereo, centre, span, mark, rate):
        records.append(margin.observe(stereo, centre, span, mark, rate))

    audit._probe(x, guide, width, prior, kind, delta, observer=collect)
    return records[0]


def observations(panel, controls, load):
    if panel["selector"] != evidence.build_id():
        raise ValueError("Detector used for this panel has changed")
    result = _manifest(panel, controls)
    items, current = [], None
    with audit.local_fits():
        for spec, digest, width, row, kind, delta in _subjects(panel, controls):
            if spec["id"] != current:
                x = load(spec)
                if (x.ndim != 2 or x.shape[1] != 2 or x.dtype != np.float32
                        or not np.isfinite(x).all() or pcm_digest(x) != digest):
                    raise ValueError("Wrong audio for the outer test")
                current = spec["id"]
            prior = row["original"]
            if prior is not None:
                prior += row["guide"]
            marks = _measure(x, row["guide"], width, prior, kind, delta)
            items.append([_key(spec, row, kind, delta), marks])
    return dict(result, items=items)


def _shadow(row, hit, quiet):
    truth, prior = row["expected"], row["original"]
    if truth is None:
        return "extra" if quiet else "ambient"
    new = abs(hit-truth)
    if prior is None:
        return "found" if new*4000 <= RATE else "unresolved"
    old = abs(prior-truth)
    if new*4000 <= RATE < old*4000:
        return "gain"
    if old*4000 <= RATE < new*4000:
        return "loss"
    return "closer" if new < old else "equal" if new == old else "worse"


def score(panel, controls, bank, *, detail=False):
    if {k: v for k, v in bank.items() if k != "items"} != _manifest(panel, controls):
        raise ValueError("Changed inputs for the outer check")
    shadows, effects, by_type, details = Counter(), Counter(), {}, []
    for case, (key, marks) in zip(_subjects(panel, controls), bank["items"], strict=True):
        spec, _, width, row, kind, delta = case
        if key != _key(spec, row, kind, delta):
            raise ValueError("Unbound or displaced candidate")
        prior = row["original"]
        if prior is not None and kind == "fixed":
            prior += delta
        if any(m[0] not in audit.METHODS for _, m in marks):
            raise ValueError("Unknown observation type")
        result = margin.assess(marks, width, prior, RATE)
        mark = None
        if result["status"] == "source_only":
            mark = [result["method"], result["offset"]]
        if kind == "shadow":
            shadows[result["status"]] += 1
            if mark:
                effects[_shadow(row, mark[1], "sha256" not in spec)] += 1
        else:
            status = audit._verdict(mark, width, row, kind, delta)
            by_type.setdefault(kind, Counter())[status] += 1
        if detail and marks:
            details.append([key, result])
    return dict(unchanged_trial=shadows, potential=effects, missed_interventions=by_type,
                details=details, approved=False)


def _one(data, panel):
    if isinstance(data, dict):
        return data
    values = [v for v in data if v["panel"] == panel["panel"]]
    if len(values) != 1:
        raise ValueError("Missing or repeated panel")
    return values[0]


def run(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel", type=Path)
    cli.add_argument("interventions", type=Path)
    opt = cli.add_mutually_exclusive_group(required=True)
    opt.add_argument("--sources", type=Path)
    opt.add_argument("--replay", type=Path)
    cli.add_argument("--ffmpeg", default="ffmpeg")
    cli.add_argument("--detail", action="store_true")
    args = cli.parse_args(argv)
    panel = evidence.read_json(args.panel)
    controls = _one(evidence.read_json(args.interventions), panel)
    if args.replay:
        report = score(panel, controls, _one(evidence.read_json(args.replay), panel),
                       detail=args.detail)
    else:
        paths = evidence.read_json(args.sources)
        with limit_scope(native=True):
            report = observations(panel, controls, lambda v: fixture(v, paths, args.ffmpeg)[0])
            score(panel, controls, report)
    print(json.dumps(report, sort_keys=True, allow_nan=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
