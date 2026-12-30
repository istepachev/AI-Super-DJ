"""Evaluate both approaches against the whole transition, including failures.

The first attempt and any bounded retries share the same sources, locked
positions, structure, handoff windows, and limiter history. Never rank partial
lanes, replace missing evidence or count a listening test as a release.
"""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import gzip
import hashlib
import json
from pathlib import Path

from superdj import onset_review as checks
from superdj import onset_route as route
from superdj import onset_safeguard
from tools import benchmark_deck_transport as transport
from tools import benchmark_master_candidates as bright
from tools import benchmark_master_readback as masters
from tools import benchmark_subdivision_path as baseline
from tools import benchmark_subdivision_previews as dry
from tools import check_subdivision_revision as revision


PROOF = "a948bdf801ee5c2a164ef8bbf3ae2f0f83c1c00eb43791e39aa5aeabc1069ceb"


def read_bank():
    blob = gzip.decompress(Path(__file__).with_name("pulse-subdivision-candidates-v1.json.gz").read_bytes())
    if hashlib.sha256(blob).hexdigest() != PROOF:
        raise ValueError("Changed paired trial archive")
    return json.loads(blob)


def _track_points(track):
    return {p[0]: p for p in track["points"]}


def _bright(track, lane, current, previous, shifts, counts, flags):
    """Reuse the original source targets, even for an adjusted native copy."""
    moved = {k: target for k, _, _, target in previous.get("moved", [])}
    moved.update({int(k): w["phase"] for k, w in previous.get("expanded", {}).items()})
    for (slot, lag, old), new in zip(masters._targets(lane, track), current, strict=True):
        if any(old[k] != new[k] for k in ("slot", "source", "target")):
            raise ValueError("Changed bright-front reference")
        prior = masters.judge(old, lag, lane["rate"], Counter())
        now = masters.judge(new, shifts.get(slot, 0) if slot in moved else lag, lane["rate"], counts)
        if ((prior == "within" or slot in moved) and now != "within"
                or prior == "late_or_early" and now in {"unresolved", "different"}):
            flags.append(dict(link=lane["side"]+".bright", slot=slot, reason=now))
        if slot in shifts and new["study"]["stable_range"] != [shifts[slot], shifts[slot]]:
            flags.append(dict(link=lane["side"]+".copy", slot=slot, reason="different_shift"))


def _extras(extra, edits, rate):
    expected = {str(w["slot"]): w["supplementary"] for w in edits if "supplementary" in w}
    if set(expected) != set(extra):
        raise ValueError("Lost or invented additional bright fronts")
    for key, proof in extra.items():
        phase = expected[key]["phase"]
        target = dict(status="measured", phase=phase, grid=0, target=round(Fraction(*phase)))
        yield int(key), route.classify(target, checks.intervals(proof, rate), rate)


def _signals(plan, trial, key):
    other = "b" if key == "a" else "a"
    out = dict(plan[key])
    for name, lane in (("deck_pcm", key), ("other_pcm", other)):
        if lane in trial["revisions"]:
            out[name] = trial["revisions"][lane]["after"]
    # Replayed masters are self-contained transition excerpts.
    out.update(master_start=0, mix_pcm=masters._id(trial["mixed"]))
    return out


def _format(plan, routes, *, detail=False):
    count, pairs, errors = Counter(), Counter(), []
    steps = [Counter() for _ in range(4)]
    sides = {}
    rate = plan["a"]["rate"]
    for s in "ab":
        _, rows, pins = baseline.audit.unpack(plan[s])
        sides[s] = []
        for row, proof in zip(rows, routes[s], strict=True):
            i = row["slot"]
            rec = checks.describe(row, proof, rate, i in pins)
            sides[s].append(rec)
            if row["status"] != "measured":
                continue
            count[rec["verdict"]] += 1
            steps[i % 4][rec["verdict"]] += 1
            if detail and rec["verdict"] != "within_250us":
                errors.append([s, i, rec["verdict"], rec["signed"]])
    for row in checks.compare(sides["a"], sides["b"], rate):
        pairs[row["verdict"]] += 1
        if detail and row["verdict"] != "within_250us":
            errors.append(["pair", row["slot"], row["verdict"], row.get("error_samples")])
    return dict(single=count, pair=pairs, steps=steps, remaining=errors)


def _review_one(n, plan, old, baseline_pair, trial, sources, previous, preflights):
    if (trial["sequence"] != n or set(trial["routes"]) != {"a", "b"}
            or set(trial["extra"]) != {"a", "b"}):
        raise ValueError("Reordered or missing trial")
    level = bright.matched_mix(baseline_pair, trial)
    if any(trial["original"][k] != trial["candidate"][k] for k in ("phase", "windows")):
        raise ValueError("Changed bass timing or handoff windows")
    diagnostics = trial["diagnostics"]
    if (not 0 <= diagnostics["max_delta"] <= 1.e-10
            or sum(diagnostics["types"].values()) != diagnostics["secondary_differences"]):
        raise ValueError("Different CPU and accelerated observations")
    curr = trial["routes"]
    result = onset_safeguard.review(plan, old, curr, mastered=True)
    flags = result["regressions"]
    counters, hits = Counter(), Counter()
    plans, changed = {}, []
    for side in "ab":
        j = int(side == "b")
        other = "ab"[1-j]
        lane, track = sources[2*(n-1)+j], baseline_pair["lanes"][side]
        if (lane["sequence"], lane["side"], lane["signature"]) != (n, side, trial["signature"]):
            raise ValueError("Changed transition signature")
        row = trial["revisions"].get(side)
        prior = previous.get((n, side), {})
        clock, edits, shifts = revision.bind(
            preflights[n, side], prior, plan[side], _track_points(lane), row, (plan[other], old[other]))
        plans[side] = dict(dry=clock, master=_signals(plan, trial, side),
                           dual=row.get("manifest", {}) if row else {})
        rate = clock["rate"]
        if row:
            for k, w in row.get("joint", {}).items():
                if w["status"] == "preview" and (
                        w["observed"] != checks.interval("isolated", old[side][int(k)][0], rate)
                        or w["isolated"] != checks.interval("isolated", curr[side][int(k)][0], rate)):
                    raise ValueError("Native front does not match the two dry readings")
        _bright(track, lane, trial["readback"][side], prior, shifts, hits, flags)
        for slot, grade in _extras(trial["extra"][side], edits, rate):
            counters["additional"] += 1
            if grade != "within_250us":
                flags.append(dict(link=side+".additional", slot=slot, reason=grade))
        _, rows, pins = baseline.audit.unpack(plan[side])
        for w in edits:
            i = w["slot"]
            obs = checks.describe(rows[i], curr[side][i], rate, i in pins)
            if obs["signed"]["isolated"] != w["after"]:
                raise ValueError("Different isolated preview result")
            changed.append([side, i, obs["verdict"]])
            if obs["verdict"] != "within_250us":
                flags.append(dict(link=side+".preview", slot=i, reason=obs["verdict"]))
        counters.update(interior=len(edits), dual=len(shifts),
                        bright=len(prior.get("moved", []))+len(prior.get("expanded", {})))
        for proof in curr[side]:
            if proof:
                for _, negatives in proof:
                    counters["nulls"] += len(negatives)
                    counters["alarms"] += sum(x[1] is not None for x in negatives)
    if counters["alarms"] or hits["alarms"] or hits["different_from_deck"]:
        flags.append(dict(link="control", slot=None, reason="false_positive_or_difference"))
    summary = _format(plan, curr)
    return dict(label=trial["label"], flags=flags, checks=result["counts"], tested=counters,
                level=level, bright=hits, edits=changed, plans=plans, **summary)


def _rank(result):
    return (result["single"]["within_250us"], result["pair"]["within_250us"],
            result["bright"]["within_250us"], -result["single"]["over_3ms"],
            -result["pair"]["over_3ms"], -abs(result["level"]))


def evaluate(data):
    """Replay all trials. Yield the unchanged measurements if every attempt failed."""
    if (data["schema"] != "subdivision-candidates-v1" or data["cleared"] is not False
            or data["baseline"] != baseline.PROOF or data["preview"] != dry.PROOF
            or data["bright"] != bright.CANDIDATES):
        raise ValueError("Invalid trial provenance")
    previous = {(z["sequence"], s): item for z in bright.read_candidates()
                for s, item in z["revisions"].items()}
    sources, _ = transport.cases()
    preflights = {(n, side): (clock, saved) for n, side, clock, saved in dry.panels(dry.read_bank())}
    original = masters.read_bank()
    trials = iter(data["pairs"])
    for n, plan, ledgers in baseline.plans(baseline.read_bank()):
        needed = any(preflights[n, s][1]["candidate"] != plan[s]["deck_pcm"] for s in "ab")
        items, reviews = [], []
        if needed:
            row = next(trials, None)
            if row is None or row["sequence"] != n or not row["trials"]:
                raise ValueError("Missing or repeated candidate")
            items = row["trials"]
            names = [item["label"] for item in items]
            if names[0] != "first" or len(names) != len(set(names)):
                raise ValueError("No original attempt or repeated label")
            for item in items:
                if item["original"] != items[0]["original"]:
                    raise ValueError("Different reference on retry")
                reviews.append(_review_one(n, plan, ledgers, original[n-1], item,
                                           sources, previous, preflights))
        chosen = max((i for i, w in enumerate(reviews) if not w["flags"]),
                     key=lambda i: _rank(reviews[i]), default=None)
        current = ledgers if chosen is None else items[chosen]["routes"]
        if chosen is None:
            counts = Counter()
            for index, key in enumerate("ab"):
                lane, track = sources[2*(n-1)+index], original[n-1]["lanes"][key]
                _bright(track, lane, track["records"], {}, {}, counts, [])
        else:
            counts = reviews[chosen]["bright"]
        yield n, plan, ledgers, current, counts, reviews, chosen
    if next(trials, None) is not None:
        raise ValueError("Unexpected transition")

def score(data, *, detail=False, requested=None):
    before, after = [dict(single=Counter(), pair=Counter(), steps=[Counter() for _ in range(4)])
                     for _ in range(2)]
    def include(total, block):
        for k in ("single", "pair"):
            total[k].update(block[k])
        for old, new in zip(total["steps"], block["steps"], strict=True):
            old.update(new)

    counts, decisions, tests, edits = (Counter() for _ in range(4))
    attempts, retained, unresolved = [], [], []
    max_change = 0.
    found = None
    for n, plan, first, last, hits, reviews, chosen in evaluate(data):
        prior = _format(plan, first)
        finished = _format(plan, last, detail=detail)
        include(before, prior)
        include(after, finished)
        counts.update(hits)
        tests.update(transitions=1, rendered=int(bool(reviews)), variants=len(reviews),
                     refused=sum(bool(w["flags"]) for w in reviews))
        if chosen is None:
            if reviews:
                retained.append(n)
            decisions["original"] += 1
        else:
            winner = reviews[chosen]
            tests.update(winner["tested"])
            decisions[winner["label"]] += 1
            max_change = max(max_change, abs(winner["level"]))
            for _, slot, grade in winner["edits"]:
                edits[slot % 4] += 1
        if detail:
            for i, review in enumerate(reviews):
                attempts.append(dict(sequence=n, selected=i == chosen,
                                     **{k: v for k, v in review.items() if k != "plans"}))
            unresolved.extend([n, *v] for v in finished["remaining"])
        if requested and n == requested[0]:
            _, side, label, action = requested
            for i, attempt in enumerate(reviews):
                if (i == chosen if label == "selected" else attempt["label"] == label):
                    if action == "dual":
                        options = attempt["plans"][side]["dual"]
                        if len(options) != 1:
                            raise ValueError("No single dual-contact plan on this side")
                        found = next(iter(options.values()))
                    else:
                        found = attempt["plans"][side][action]
    if requested:
        if found is None:
            raise ValueError("No matching trial for this transition")
        return found
    return dict(cleared=False, playback_changed=False, advisory_only=True,
                tested=tests, decisions=decisions, original=before, selected=after, bright=counts,
                subdivision_edits=[edits[k] for k in range(4)], retained=retained,
                max_selected_level_change_db=max_change, attempts=attempts, remaining=unresolved)


def run(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--detail", action="store_true")
    cli.add_argument("--plan", nargs=2, metavar=("SEQUENCE", "SIDE"))
    cli.add_argument("--stage", choices=("master", "dry", "dual"), default="master")
    cli.add_argument("--attempt", default="selected")
    options = cli.parse_args(argv)
    requested = None
    if options.plan:
        num, side = options.plan
        if not num.isdigit() or side not in ("a", "b"):
            cli.error("Use a transition number and a or b")
        requested = (int(num), side, options.attempt, options.stage)
    print(json.dumps(score(read_bank(), detail=options.detail, requested=requested),
                     ensure_ascii=False, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
