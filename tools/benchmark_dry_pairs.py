"""Cross-check first-stage measurements against the independently read masters.

The PCM-free manifest is reproducible with both source and isolated renders.
Nothing in the preflight API reads the opponent, transfer or master evidence.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json

from superdj import onset_programme as programme
from superdj import onset_review as checks
from tools import benchmark_subdivision_path as baseline
from tools import review_dry_pair as dry


ISOLATED = "9618488c5f91580ace361dc18f8c1640cfc86686c6481f8334793e218236f1ae"

PROGRAMME = "fbcd0c5b330a2fb43782ebf34701d1c03f93f2b85890297b5778657388e23ca6"


def _programme(sequence, side, job, rows, links):
    """Match the renderer's two-signal subset on the very same deck audio."""
    witnesses = []
    cells, grid, phases = [], [], []
    for c, row, link in zip(job["cells"], rows, links, strict=True):
        supported = row["role"] == "drums" and row["status"] == "measured"
        cells.append([c[0], row["source"], row["status"], supported, None])
        grid.append(row["grid"])
        phases.append(row["phase"] if supported else None)
        witnesses.append(link if supported else None)
    section = dict(cells=cells, target_frames=grid, exact_phase=phases)
    values = programme._rows(section, job["source_frames"][-1], job["output_frames"][-1])
    measurements = [v for v in witnesses if v is not None]
    unknown = sum(checks.interval("isolated", v, job["rate"]) is None for v in measurements)
    key = [sequence, side, job["source_pcm"], job["deck_pcm"],
           programme._digest(values), programme._digest(witnesses)]
    return key, len(measurements), unknown


def before(paths):
    if paths["a"]["rate"] != paths["b"]["rate"]:
        raise ValueError("Incompatible dry rates")
    plan = dict(schema="dry-pair-clock-v1", rate=paths["a"]["rate"])
    keys = ("source_pcm", "deck_pcm", "cells", "source_frames", "output_frames", "pins")
    plan.update({s: {k: paths[s][k] for k in keys} for s in "ab"})
    dry.unpack(plan)
    return plan


def _audit(comparison, initial, final):
    if final in {"within_250us", "within_3ms", "over_3ms"}:
        comparison[initial+"_"+final] += 1
        if initial == "unknown" or (final == "over_3ms" and initial not in {"over_3ms", "near_3ms"}):
            raise ValueError("Incompatible final validation or missed drift")
    else:
        comparison[initial+"_unverified"] += 1


def score(bank, *, details=False):
    totals = Counter()
    single, joint, deck, pairs = [Counter() for _ in range(4)]
    index, examples = [], []
    captured = []
    readings, missing = 0, 0
    contacts, common = Counter(), Counter()
    for n, paths, ledgers in baseline.plans(bank):
        plan = before(paths)
        rate = plan["rate"]
        # Extract only the independent first link. Its exact fingerprint
        # must also match the fresh session that never loaded the master.
        records = {side: [r[0] if r else None for r in ledgers[side]] for side in "ab"}
        pre = dry.assemble(plan, records)
        index.append([n, pre["clock_sha256"], pre["observations_sha256"]])
        totals.update(transitions=1, lanes=2, all_slots=sum(len(plan[s]["cells"]) for s in "ab"))
        post = {}
        for side in "ab":
            _, rows, locked = baseline.audit.unpack(paths[side])
            key, measured, unknown = _programme(n, side, paths[side], rows, records[side])
            captured.append(key)
            readings += measured
            missing += unknown
            totals["locked"] += len(locked)
            single.update(pre["summary"][side])
            post[side] = []
            for row, record, first in zip(rows, ledgers[side], pre["rows"][side], strict=True):
                last = checks.describe(row, record, rate, row["slot"] in locked)
                post[side].append(last)
                if row["status"] == "measured":
                    if row["role"] == "drums":
                        contacts[first["verdict"]] += 1
                    totals["measured"] += 1
                    _audit(deck, first["verdict"], last["verdict"])
                if details and first["verdict"] in {"over_3ms", "near_3ms"}:
                    examples.append(dict(sequence=n, side=side, final=last["verdict"], **first))
        double = checks.compare(post["a"], post["b"], rate)
        joint.update(pre["summary"]["b_minus_a"])
        for last, first in zip(double, pre["rows"]["b_minus_a"], strict=True):
            if last["slot"] != first["slot"]:
                raise ValueError("Wrong subdivision when comparing decks")
            if all(pre["rows"][s][first["slot"]]["status"] == "measured" for s in "ab"):
                common[first["verdict"]] += 1
            _audit(pairs, first["verdict"], last["verdict"])
            if details and first["verdict"] in {"over_3ms", "near_3ms"}:
                examples.append(dict(sequence=n, side="b-a", final=last["verdict"], **first))
    if dry.identity(index) != ISOLATED:
        raise ValueError("A fresh independent render has different input or observations")
    if programme._digest(captured) != PROGRAMME:
        raise ValueError("Renderer's short windows differ from the original measurement")
    embedded = dict(digest=PROGRAMME, measured=readings, stable=readings-missing, unknown=missing,
                    individual=contacts, pair=common)
    return dict(cleared=False, totals=totals, programme=embedded,
                individual=single, pair=joint, individual_final=deck,
                pair_final=pairs, study=examples)


def run(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--detail", action="store_true")
    group.add_argument("--plan", type=int)
    args = cli.parse_args(argv)
    bank = baseline.read_bank()
    if args.plan is not None:
        for n, paths, _ in baseline.plans(bank):
            if n == args.plan:
                print(json.dumps(before(paths), allow_nan=False))
                return 0
        cli.error("No such transition")
    print(json.dumps(score(bank, details=args.detail), allow_nan=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
