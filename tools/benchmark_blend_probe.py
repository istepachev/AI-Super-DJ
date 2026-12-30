"""Evaluate pre-master warnings at the exact side and subdivision in 48 attempts.

Dry observations and their negative controls are frozen separately from
the final verdict. A warning elsewhere in the same transition is a miss
AND a false alarm. In particular a pair warning is not a single-side hit.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

from superdj import onset_foreground as screen
from tools import benchmark_dry_pairs as original
from tools import benchmark_isolated_candidates as clean
from tools import benchmark_subdivision_candidates as candidates
from tools import blend_provenance as checks
from tools.review_dry_pair import identity


PROOF = "4da377d3a1706bda169dc4e194feb70d4a747fe11ccd4163156dd474dce8b86f"


def read_bank():
    blob = gzip.decompress(Path(__file__).with_name("pulse-blend-probes-v1.json.gz").read_bytes())
    if hashlib.sha256(blob).hexdigest() != PROOF:
        raise ValueError("Changed pre-mix probe archive")
    return json.loads(blob)


def _events(flags):
    return {(z["link"].split(".", 1)[0], z["slot"]) for z in flags}


def compare(counters, expected, proposed):
    """Count complete attempts and individual locations separately."""
    overlap = expected & proposed
    missed, extra = expected-proposed, proposed-expected
    counters.update(attempts=1, warnings=int(bool(proposed)), rejected=int(bool(expected)),
                    caught=int(bool(expected and not missed)), missed=int(bool(missed)),
                    false_attempts=int(bool(extra)), clean=int(not proposed and not expected),
                    exact_attempts=int(proposed == expected), events=len(expected),
                    true_events=len(overlap), missed_events=len(missed), false_events=len(extra))
    return dict(caught=sorted(overlap), missed=sorted(missed), extra=sorted(extra))


def _required(revision):
    return {s: [i for side, i, _ in revision["edits"] if s == side] for s in "ab"}


def _plans(n, label, old, revision, trial, pack, first):
    before = original.before(old)
    after = original.before({s: revision["plans"][s]["master"] for s in "ab"})
    if ((pack["sequence"], pack["attempt"]) != (n, label)
            or pack["signature"] != trial["signature"] or trial["label"] != label
            or pack["clocks"] != [identity(before), identity(after)]
            or pack["required"] != _required(revision)):
        raise ValueError("Different trial, input clock or contact list")
    if set(pack["probes"]) != set(checks.MODES):
        raise ValueError("Missing or repeated probe")
    expected = {"before", "after"} if first else {"after"}
    if any(set(sample) != expected for sample in pack["probes"].values()):
        raise ValueError("Missing reference or duplicate baseline")
    return before, after


def evaluate(archive, bank, *, detail=False, requested=None):
    if (archive["schema"] != "blend-probes-v1" or archive["cleared"] is not False
            or archive["baseline"] != candidates.PROOF or archive["dry"] != clean.ISOLATED):
        raise ValueError("Invalid probe provenance")
    index = {x["sequence"]: x["trials"] for x in bank["pairs"]}
    trials = iter(archive["trials"])
    sweep = {(z["sequence"], z["attempt"], z["item"]): z for z in archive["steps"]}
    if len(sweep) != len(archive["steps"]):
        raise ValueError("Duplicate strength trials")
    tests = ["isolated", *checks.MODES, "joint", "common"]
    attempts, first = ({m: Counter() for m in tests} for _ in range(2))
    controls = {m: Counter() for m in checks.MODES}
    details, steps, digest = [], [], []
    recipe = None
    for n, plan, ledgers, _, _, reviews, chosen in candidates.evaluate(bank):
        references = {}
        for i, review in enumerate(reviews):
            entry = next(trials, None)
            label = review["label"]
            if entry is None:
                raise ValueError("Incomplete trial list")
            trial = index[n][i]
            before, after = _plans(n, label, plan, review, trial, entry, not i)
            dry = clean.isolated(trial["routes"])
            digest.append([n, label, identity(after), identity(dry)])
            early = clean.compare(before, after, clean.isolated(ledgers), dry)
            required = entry["required"]
            # Only the two dry inputs and requested edit indices are
            # arguments to the predictor. No measured mix or verdict.
            clock = {s: dict(before[s], rate=before["rate"]) for s in "ab"}
            alerts = {"isolated": early}
            bundles = entry["probes"]
            for mode in checks.MODES:
                subset = bundles[mode]
                if not i:
                    references[mode] = checks.verify(
                        mode, subset["before"], before, ledgers, controls[mode])
                new = checks.verify(mode, subset["after"], after, trial["routes"], controls[mode])
                analysis = screen.compare(clock, references[mode], new, required=required)
                alerts[mode] = analysis["concerns"]
            if n in checks.STRESS:
                for key in ("before", "after") if not i else ("after",):
                    item = sweep.pop((n, label, key), None)
                    if item is None:
                        raise ValueError("Incomplete ablation")
                    steps.append(checks.sensitivity(n, label, key, bundles, item, before["rate"]))
            predicted = {mode: _events(flags) for mode, flags in alerts.items()}
            predicted["joint"] = set.union(*(predicted[m] for m in checks.MODES))
            predicted["common"] = set.intersection(*(predicted[m] for m in checks.MODES))
            actual = _events(review["flags"])
            metrics = {m: compare(attempts[m], actual, predicted[m]) for m in tests}
            if not i:
                for m in tests:
                    compare(first[m], actual, predicted[m])
            if detail:
                details.append(dict(sequence=n, attempt=label, selected=i == chosen, metrics=metrics,
                                    warnings=alerts, actual=review["flags"]))
            if requested == (n, label):
                recipe = dict(before=before, after=after, required=required)
    if next(trials, None) is not None or sweep or identity(digest) != clean.ISOLATED:
        raise ValueError("Unexpected trials or changed independent measurements")
    if requested is not None:
        if not recipe:
            raise ValueError("No matching probe")
        return recipe
    return dict(advisory_only=True, cleared=False, playback_changed=False, sha256=PROOF,
                attempts=attempts, first=first, controls=controls, steps=steps, details=details)


def run(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--detail", action="store_true")
    cli.add_argument("--plan", nargs=2, metavar=("SEQUENCE", "ATTEMPT"))
    args = cli.parse_args(argv)
    which = (int(args.plan[0]), args.plan[1]) if args.plan else None
    answer = evaluate(read_bank(), candidates.read_bank(), detail=args.detail, requested=which)
    print(json.dumps(answer, allow_nan=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
