"""Compare two signed dry pairs or two sets of post-master reports.

Dry inputs are PLAN DETAIL for each version. Otherwise give PLAN_A REPORT_A
PLAN_B REPORT_B for each version. Refuse a different source clock even when
the new output would have a better-looking summary.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from superdj import onset_review as checks
from superdj import onset_safeguard
from tools import review_dry_pair as dry
from tools import review_subdivision_path as path


def _bound(plan, report, records, schema):
    if (report.get("schema") != schema or report.get("cleared") is not False
            or report.get("advisory_only") is not True or report["rate"] != plan["rate"]
            or report.get("clock_sha256") != dry.identity(plan)
            or report.get("observations_sha256") != dry.identity(records)):
        raise ValueError("Unbound or modified measurements")


def unpack(files, *, mastered):
    if not mastered:
        plan, report = files
        dry.unpack(plan)
        if "measurements" not in report:
            raise ValueError("Re-run dry pair with --detail for signed observations")
        observations = report["measurements"]
        _bound(plan, report, observations, "dry-pair-readback-v1")
        clock = {key: dict(plan[key], rate=plan["rate"]) for key in "ab"}
        return clock, observations
    pa, a, pb, b = files
    if (pa["other_pcm"] != pb["deck_pcm"] or pb["other_pcm"] != pa["deck_pcm"]
            or pa["deck_pcm"] == pb["deck_pcm"]
            or any(pa[k] != pb[k] for k in ("rate", "frames", "mix_pcm", "master_start"))):
        raise ValueError("Different opponent or master interval")
    clock, records = {}, {}
    for key, plan, report in (("a", pa, a), ("b", pb, b)):
        _, rows, _ = path.unpack(plan)
        raw = [v["proof"] for v in report["rows"]]
        _bound(plan, report, raw, "subdivision-path-readback-v1")
        records[key] = []
        for row, item, proof in zip(rows, report["rows"], raw, strict=True):
            if any(row[k] != item[k] for k in row):
                raise ValueError("Changed source event")
            records[key].append(checks.compact(proof, plan["rate"])
                                if isinstance(proof, dict) else proof)
        clock[key] = plan
    return clock, records


def compare(before, after, *, mastered):
    clock, first = unpack(before, mastered=mastered)
    new, last = unpack(after, mastered=mastered)
    fields = ("source_pcm", "rate", "source_frames", "output_frames", "cells", "pins")
    if any(dry.identity(clock[s][k]) != dry.identity(new[s][k]) for s in "ab" for k in fields):
        raise ValueError("Changed sources, subdivision clock, roles or locks")
    summary = onset_safeguard.review(clock, first, last, mastered=mastered)
    return dict(summary, before_sha256=dry.identity(clock), after_sha256=dry.identity(new))


def run(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dry", action="store_true")
    for option in ("--before", "--after"):
        cli.add_argument(option, type=Path, nargs="+", required=True)
    args = cli.parse_args(argv)
    def read(paths):
        if len(paths) != (2 if args.dry else 4):
            cli.error("Supply PLAN REPORT for each dry pair or for each individual master lane")
        return [json.loads(p.read_text("utf-8-sig")) for p in paths]
    output = compare(read(args.before), read(args.after), mastered=not args.dry)
    print(json.dumps(output, allow_nan=False, sort_keys=True))
    return int(bool(output["regressions"]))


if __name__ == "__main__":
    raise SystemExit(run())
