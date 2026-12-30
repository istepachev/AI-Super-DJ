"""Audit the late source-only search under physical and clock interventions.

Run against a signed --live panel from tools.separated_evidence. Reuse its
preceding detector decisions, but rerun the complete supplemental search
on the stereo. The true instants are never passed to that search. Neither
a missing mark nor one outside the tested cell is a successful alignment.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from superdj.onset_inspection import recheck_contact
from superdj.pulse_spatial import local_fits
from superdj.resource_limits import limit_scope
from tools import separated_evidence as evidence
from tools.benchmark_separated_onsets import RATE, fixture, pcm_digest, read_cases


METHODS = frozenset({
    "predicted_corner", "tonal_corner", "noise_rise", "noise_edge", "isolated_step",
    "burst_jump", "bass_step", "spatial_sweep", "tonal_decay", "harmonic", "resonance",
    "sweep_profile", "directional_burst", "low_body", "predicted_bass",
})
# An old mark may legitimately leave the slot on translation. Record even
# those refusals. Repeat the two widest interventions with a moving clock.
FIXED = (-816, -24, -1, 1, 24, 816)
WIDE = (-816, 816)
PROBES = (("same", 0), *(("fixed", n) for n in FIXED), *(("joint", n) for n in WIDE),
          ("swap", 0), ("flip", 0), ("half", 0), ("silence", 0), ("reverse", 0))
SCHEMA = "contact-physical-audit-v1"


def _inputs(panel):
    evidence.rescore(panel)
    if not panel["live"]:
        raise ValueError("This audit uses fresh separation decisions")
    for spec, scene in zip(read_cases(panel["panel"]), panel["scenes"], strict=True):
        rows = [dict(zip(evidence.COLUMNS, v, strict=True)) for v in scene[-1]]
        for k, row in enumerate(rows):
            if row["method"] not in METHODS:
                continue
            if row["evidence"] != "source_only" or row["first"] is None:
                raise ValueError("Expected a late source-only observation")
            guide = row["guide"]
            step = min(abs(guide-rows[i]["guide"]) for i in (k-1, k+1) if 0 <= i < len(rows))
            yield spec, scene[3], step, row


def _probe(x, guide, width, prior, kind, delta, *, observer=None):
    y = x
    if delta:
        # Never wrap the other end of the audio into a test crop.
        y = np.zeros_like(x)
        if delta > 0:
            y[delta:] = x[:-delta]
        else:
            y[:delta] = x[-delta:]
        if kind == "joint":
            guide += delta
        if prior is not None:
            prior += delta
    elif kind == "flip":
        y = -x
    elif kind == "swap":
        y = x[:, ::-1]
    elif kind == "half":
        y = x*.5
    elif kind == "silence":
        y = np.zeros_like(x)
    elif kind == "reverse":
        y = x.copy()
        half = (width-1)//2
        cell = slice(guide-half, guide+half+1)
        y[cell] = x[cell][::-1]
    elif kind != "same":
        raise ValueError("Unknown intervention")
    read = recheck_contact if observer is None else observer
    mark = read(y, guide, width, prior, RATE)
    if mark is not None:
        return [mark["method"], int(mark["frame"]-guide)]


def subject(identifier, digest, width, row):
    return [identifier, digest, row["slot"], row["guide"], width, row["original"],
            row["first"], row["method"]]


def observations(panel, load):
    if panel["selector"] != evidence.build_id():
        raise ValueError("The live report used a different detector")
    items, current = [], None
    with local_fits():
        for spec, digest, width, row in _inputs(panel):
            if spec["id"] != current:
                stereo = load(spec)
                if (pcm_digest(stereo) != digest or stereo.ndim != 2 or stereo.shape[1] != 2
                        or stereo.dtype != np.float32 or not np.isfinite(stereo).all()):
                    raise ValueError("Not the stereo used for the live report")
                current = spec["id"]
            prior = row["original"]
            if prior is not None:
                prior += row["guide"]
            measures = [_probe(stereo, row["guide"], width, prior, kind, delta)
                        for kind, delta in PROBES]
            items.append([subject(current, digest, width, row), measures])
    return dict(schema=SCHEMA, selector=panel["selector"], panel=panel["panel"], rate=RATE,
                probes=[list(p) for p in PROBES], items=items)


def _verdict(mark, width, row, kind, delta):
    step = delta if kind == "fixed" else 0
    timed = row["first"]+step
    prior = row["original"]
    if mark is not None:
        if (type(mark) is not list or len(mark) != 2 or mark[0] not in METHODS
                or type(mark[1]) is not int or 2*abs(mark[1]) >= width):
            raise ValueError("Invalid measured onset")
    if kind == "same":
        if mark != [row["method"], row["first"]]:
            raise ValueError("Unmodified stereo did not reproduce the original decision")
        return "baseline"
    if kind in {"silence", "reverse"}:
        return "rejected" if mark is None else "response"
    if mark is None:
        if prior is not None and 2*abs(prior+step) >= width:
            return "prior_outside"
        return "mark_outside" if 2*abs(timed) >= width else "missing"
    if abs(mark[1]-timed)*4000 > RATE:
        return "displaced"
    return "same_sample" if mark[1] == timed else "within_250us"


def score(panel, bank, *, detail=False):
    if (bank.get("schema") != SCHEMA or bank["selector"] != panel["selector"]
            or bank["panel"] != panel["panel"] or bank["rate"] != RATE
            or bank["probes"] != [list(p) for p in PROBES]):
        raise ValueError("Incompatible intervention manifest")
    counts, by_type, exceptions = Counter(), {}, []
    for (spec, digest, width, row), (key, marks) in zip(_inputs(panel), bank["items"], strict=True):
        if key != subject(spec["id"], digest, width, row):
            raise ValueError("Changed observation or missing subject")
        for (kind, delta), mark in zip(PROBES, marks, strict=True):
            status = _verdict(mark, width, row, kind, delta)
            counts[status] += 1
            by_type.setdefault(kind, Counter())[status] += 1
            if detail and status not in {"baseline", "same_sample", "within_250us", "rejected"}:
                exceptions.append([key[0], row["slot"], row["method"], kind, delta, status, mark])
    return dict(counts=counts, interventions=by_type, exceptions=exceptions, approved=False)


def run(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel", type=Path)
    opt = cli.add_mutually_exclusive_group(required=True)
    opt.add_argument("--sources", type=Path)
    opt.add_argument("--replay", type=Path)
    cli.add_argument("--ffmpeg", default="ffmpeg")
    cli.add_argument("--detail", action="store_true")
    args = cli.parse_args(argv)
    panel = evidence.read_json(args.panel)
    if args.replay:
        bank = evidence.read_json(args.replay)
        if isinstance(bank, list):
            matches = [record for record in bank if record["panel"] == panel["panel"]]
            if len(matches) != 1:
                raise ValueError("Expected one matching intervention report")
            bank = matches[0]
        report = score(panel, bank, detail=args.detail)
    else:
        paths = evidence.read_json(args.sources)
        with limit_scope(native=True):
            report = observations(panel, lambda v: fixture(v, paths, args.ffmpeg)[0])
            score(panel, report)
    print(json.dumps(report, sort_keys=True, allow_nan=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
