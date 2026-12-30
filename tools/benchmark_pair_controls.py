"""Audit preflight timing across all frozen source plans. Local, no render.

Forecasts use only original grids, observed events and the intended changes.
Historical master readings are consulted *after* freezing each proposal.
They describe the old mix only and cannot validate a new clock.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json

from superdj.onset_pair import compare_controls
from superdj.onset_subset import shortlist
from tools import benchmark_subdivision_path as baseline


def forecast(plans):
    a, b = plans["a"], plans["b"]
    if a["rate"] != b["rate"] or a["output_frames"] != b["output_frames"]:
        raise ValueError("Both decks must use the same output clock")
    left, right = [(v["cells"], v["source_frames"]) for v in (a, b)]
    args = left, right, a["output_frames"], a["rate"]
    return (compare_controls(*args), shortlist(*args, bounded=False), shortlist(*args))


def _history(plans, ledgers, preview, totals):
    for side in "ab":
        spec, rows, locked = baseline.audit.unpack(plans[side])
        for row, record in zip(rows, ledgers[side], strict=True):
            i = row["slot"]
            v = baseline.checks.describe(row, record, spec["rate"], i in locked)
            if row["status"] == "measured":
                group = "alert" if i in preview["check_slots"] else "remaining"
                totals[group]["observations"] += 1
                totals[group]["grid_"+v["master"]["vs_grid"]] += 1
                totals[group]["transport_"+v["verdict"]] += 1


def score(bank, *, details=False):
    stages = ("proposed", "preserve_thresholds", "bounded")
    observations = {k: {"deck": Counter(), "pair": Counter()} for k in stages}
    totals = {k: Counter() for k in stages}
    history = {k: Counter() for k in ("alert", "remaining")}
    entries = []
    for n, plans, ledgers in baseline.plans(bank):
        preview, comparison, bounded = forecast(plans)
        for k, view in zip(stages, (preview, comparison["forecast"], bounded["forecast"]), strict=True):
            totals[k].update(transitions=1, slots=view["slots"], check=len(view["check_slots"]),
                             shifted=sum(len(s) for s in view["shifted"].values()))
            for stream, series in view["observations"].items():
                observations[k]["pair" if stream == "b_minus_a" else "deck"].update(series["counts"])
        _history(plans, ledgers, preview, history)
        if details:
            entries.append(dict(sequence=n, original=preview, preserve_thresholds=comparison,
                                bounded=bounded))
    return dict(advisory_only=True, playback_changed=False, forecasts=observations,
                totals=totals, history_old_clock_only=history, pairs=entries)


def run(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--detail", action="store_true")
    args = cli.parse_args(argv)
    print(json.dumps(score(baseline.read_bank(), details=args.detail), allow_nan=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
