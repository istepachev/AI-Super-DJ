"""Cross-check first-stage measurements against the independently read masters.

The PCM-free manifest is reproducible with both source and isolated renders.
Nothing in the preflight API reads the opponent, transfer or master evidence.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json

from superdj import onset_review as checks
from tools import benchmark_subdivision_path as baseline
from tools import review_dry_pair as dry


ISOLATED = "9618488c5f91580ace361dc18f8c1640cfc86686c6481f8334793e218236f1ae"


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
            totals["locked"] += len(locked)
            single.update(pre["summary"][side])
            post[side] = []
            for row, record, first in zip(rows, ledgers[side], pre["rows"][side], strict=True):
                last = checks.describe(row, record, rate, row["slot"] in locked)
                post[side].append(last)
                if row["status"] == "measured":
                    totals["measured"] += 1
                    _audit(deck, first["verdict"], last["verdict"])
                if details and first["verdict"] in {"over_3ms", "near_3ms"}:
                    examples.append(dict(sequence=n, side=side, final=last["verdict"], **first))
        double = checks.compare(post["a"], post["b"], rate)
        joint.update(pre["summary"]["b_minus_a"])
        for last, first in zip(double, pre["rows"]["b_minus_a"], strict=True):
            if last["slot"] != first["slot"]:
                raise ValueError("Wrong subdivision when comparing decks")
            _audit(pairs, first["verdict"], last["verdict"])
            if details and first["verdict"] in {"over_3ms", "near_3ms"}:
                examples.append(dict(sequence=n, side="b-a", final=last["verdict"], **first))
    if dry.identity(index) != ISOLATED:
        raise ValueError("A fresh independent render has different input or observations")
    return dict(cleared=False, totals=totals, individual=single, pair=joint, individual_final=deck,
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
