"""Compare first-stage objections with independent re-reads of 48 mix trials.

Each dry measurement was repeated using only the two source files, their
clocks and the two isolated candidate renders. The compact test shares the
first link of the route archive only after checking the independent digest.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json

from superdj import onset_safeguard
from tools import benchmark_dry_pairs as original
from tools import benchmark_subdivision_candidates as candidates
from tools import review_dry_pair as dry


ISOLATED = "cb1c56cc263161cbfe94f4a343a81eda35d0e07a18559aa8d849c40c994c4567"


def isolated(routes):
    return {s: [w[0] if w is not None else None for w in routes[s]] for s in "ab"}


def compare(first, last, before, after):
    """Check dry PCM identities and clocks with no access to the master."""
    dry.unpack(first)
    dry.unpack(last)
    if first["rate"] != last["rate"]:
        raise ValueError("Different rates")
    for s in "ab":
        if any(first[s][k] != last[s][k] for k in first[s] if k != "deck_pcm"):
            raise ValueError("Changed source, guides, locks or phase")
    clock = {s: dict(first[s], rate=first["rate"]) for s in "ab"}
    return onset_safeguard.review(clock, before, after, mastered=False)["regressions"]


def trials(data):
    """Project measured candidate decks before calling any post-mix judge."""
    source = candidates.baseline
    bank = {pair["sequence"]: pair["trials"] for pair in data["pairs"]}
    for n, plan, ledgers in source.plans(source.read_bank()):
        if n not in bank:
            continue
        first = original.before(plan)
        before = isolated(ledgers)
        for test in bank[n]:
            last = original.before(plan)
            for s, revision in test["revisions"].items():
                last[s]["deck_pcm"] = revision["after"]
            after = isolated(test["routes"])
            flags = compare(first, last, before, after)
            yield n, test["label"], last, dry.identity(after), flags


def score(data, *, detail=False, requested=None):
    checks, index, available = {}, [], None
    for n, label, clock, observed, early in trials(data):
        index.append([n, label, dry.identity(clock), observed])
        if requested == (n, label):
            available = clock
        checks[n, label] = early
    if dry.identity(index) != ISOLATED:
        raise ValueError("Independent isolated trials differ")
    totals, first, details = Counter(), Counter(), []
    for n, _, _, _, _, reviews, chosen in candidates.evaluate(data):
        for i, review in enumerate(reviews):
            label = review["label"]
            early = checks.pop((n, label))
            full = review["flags"]
            # The post check also reads the final mix. Compare objections
            # by link, position and reason, not just by total counts.
            actual = [v for v in full if v["link"].endswith(".isolated")]
            if actual != early:
                raise ValueError("Preflight differs from the later isolated links")
            verdict = "early" if early else ("post_only" if full else "unchallenged")
            totals[verdict] += 1
            if i == 0:
                first[verdict] += 1
            if detail:
                details.append(dict(sequence=n, attempt=label, selected=i == chosen,
                                    dry=early, full=full, verdict=verdict))
    if checks:
        raise ValueError("Trials not evaluated")
    if requested is not None:
        if available is None:
            raise ValueError("No matching isolated mix trial")
        return available
    return dict(advisory_only=True, cleared=False, playback_changed=False, sha256=ISOLATED,
                attempts=totals, first=first, details=details)


def run(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--detail", action="store_true")
    cli.add_argument("--plan", nargs=2, metavar=("SEQUENCE", "ATTEMPT"))
    options = cli.parse_args(argv)
    requested = None
    if options.plan:
        n, label = options.plan
        if not n.isdigit():
            cli.error("Use a transition number")
        requested = (int(n), label)
    print(json.dumps(score(candidates.read_bank(), detail=options.detail, requested=requested),
                     ensure_ascii=False, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
