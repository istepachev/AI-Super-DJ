"""Audit a second low-frequency component without replacing any primary onset.

All stereo searches use only the guides and unadjusted measurement. The
instrument selection, protected status and injected times are used exclusively
in the retrospective report. Both correct detections and conflicts are kept.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from superdj.onset_companion import candidate
from superdj.pulse_spatial import local_fits
from superdj.resource_limits import limit_scope
from tools import review_contact_invariance as audit, separated_evidence as evidence
from tools.benchmark_separated_onsets import RATE, fixture, read_cases, pcm_digest


SCHEMA = "second-body-audit/1"


def _key(clocks):
    raw = json.dumps(clocks, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _width(clock, i):
    return min(abs(clock[k][0]-clock[i][0]) for k in (i-1, i+1) if 0 <= k < len(clock))


def measure(stereo, clock):
    """clock consists of pairs of an absolute guide and prior in sample frames."""
    if (len(clock) < 2 or any(type(g) is not int or (p is not None and type(p) is not int)
                              or not 0 <= g < len(stereo) for g, p in clock)
            or any(a[0] >= b[0] for a, b in zip(clock, clock[1:]))
            or stereo.dtype != np.float32 or stereo.ndim != 2 or stereo.shape[1] != 2
            or not np.isfinite(stereo).all()):
        raise ValueError("Invalid source or clock")
    out = []
    for i, (g, p) in enumerate(clock):
        w = _width(clock, i)
        report = candidate(stereo, g, w, p, RATE)
        if report is None:
            continue
        checks = []
        for kind, delta in audit.PROBES:
            hit = audit._probe(stereo, g, w, p, kind, delta, observer=candidate)
            checks.append(None if hit is None else hit[1])
        out.append([i, report["frame"]-g, [t-g for t in report["trials"]],
                    report["competing"], checks])
    return out


def _cases(panel):
    evidence.rescore(panel)
    if panel["live"] is not True:
        raise ValueError("Expected a complete separation pass")
    for spec, scene in zip(read_cases(panel["panel"]), panel["scenes"], strict=True):
        rows = [dict(zip(evidence.COLUMNS, values, strict=True)) for values in scene[-1]]
        clock = [[r["guide"], None if r["original"] is None else r["original"]+r["guide"]]
                 for r in rows]
        yield spec, [spec["id"], scene[3], _key(clock)], clock, rows


def observations(panel, load):
    items = []
    with local_fits():
        for spec, label, clock, _ in _cases(panel):
            stereo = load(spec)
            if pcm_digest(stereo) != label[1]:
                raise ValueError("Changed stereo crop")
            items.append([label, measure(stereo, clock)])
    return dict(schema=SCHEMA, panel=panel["panel"], anchors=panel["bank"], rate=RATE,
                probes=[list(v) for v in audit.PROBES], items=items)


def _check(offset, times, rivals, shifts, width, prior):
    if (type(offset) is not int or len(times) != 30 or offset not in times[:4]
            or any(type(t) is not int or 2*abs(t) >= width or
                   prior is not None and abs(prior-t)*4000 <= RATE for t in times)
            or (max(times)-min(times))*4000 > RATE or len(rivals) != 6
            or any(type(b) is not bool for b in rivals)):
        raise ValueError("Invalid six-search contact")
    if len(shifts) != len(audit.PROBES) or shifts[0] != offset:
        raise ValueError("Contact did not reproduce")
    for (kind, delta), measured in zip(audit.PROBES, shifts, strict=True):
        if measured is not None and (type(measured) is not int or 2*abs(measured) >= width):
            raise ValueError("Intervention outside the original slot")
        fixed = delta if kind == "fixed" else 0
        if kind in {"silence", "reverse"}:
            yield "negative" if measured is None else "false_alarm"
        elif measured is None:
            if prior is not None and 2*abs(prior+fixed) >= width:
                yield "prior_outside"
            else:
                yield "mark_outside" if 2*abs(offset+fixed) >= width else "missing"
        elif kind == "same":
            yield "baseline"
        else:
            gap = abs(measured-offset-fixed)
            yield "same_sample" if gap == 0 else "near" if gap*4000 <= RATE else "different"


def score(panel, bank, *, detail=False):
    """Report alternatives. No best-of-many substitution using known labels."""
    if (bank["schema"] != SCHEMA or bank["panel"] != panel["panel"]
            or bank["anchors"] != panel["bank"] or bank["rate"] != RATE
            or bank["probes"] != [list(p) for p in audit.PROBES]):
        raise ValueError("Changed test conditions")
    counts, checks, kinds = Counter(), Counter(), Counter()
    details = []
    for case, (bound, findings) in zip(_cases(panel), bank["items"], strict=True):
        spec, label, clock, rows = case
        if label != bound:
            raise ValueError("Changed guide, prior or stereo")
        counts["cells"] += len(rows)
        last = -1
        for i, offset, times, rivals, shifts in findings:
            if type(i) is not int or not last < i < len(rows):
                raise ValueError("Disordered or duplicate companion")
            last = i
            row = rows[i]
            prior = row["original"]
            controls = Counter(_check(offset, times, rivals, shifts, _width(clock, i), prior))
            checks.update(controls)
            current = row["instrument"]
            same = current is not None and abs(current-offset)*4000 <= RATE
            counts["found"] += 1
            if same:
                counts["similar"] += 1
                continue
            counts["different"] += 1
            counts["protected"] += row["evidence"] == "protected"
            counts["with_competitor"] += any(rivals)
            counts["all_controls"] += controls["negative"] == 2 and (
                controls["same_sample"]+controls["near"] == len(audit.PROBES)-3)
            reference = row["expected"]
            if reference is None:
                kinds["ambient" if "sha256" in spec else "quiet"] += 1
                lag = None
            else:
                lag = offset-reference
                kinds["within_250us" if abs(lag)*4000 <= RATE else "other_time"] += 1
            if detail:
                details.append(dict(scene=label[0], slot=i, selected=current, alternative=offset,
                                    label_error=lag, evidence=row["evidence"], kind=row["kind"],
                                    conflicting_views=sum(rivals), controls=controls))
    return dict(counts=counts, controls=checks, alternatives=kinds, details=details,
                advisory_only=True, playback_changed=False, approved=False)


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
            matching = [r for r in bank if r["panel"] == panel["panel"]]
            if len(matching) != 1:
                raise ValueError("Need one matching panel")
            bank = matching[0]
        result = score(panel, bank, detail=args.detail)
    else:
        paths = evidence.read_json(args.sources)
        with limit_scope(native=True):
            result = observations(panel, lambda v: fixture(v, paths, args.ffmpeg)[0])
            score(panel, result)
    print(json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
