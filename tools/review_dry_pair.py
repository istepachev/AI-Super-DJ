"""Audit one pair directly from its two isolated renders before mixing."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

from superdj import onset_dry as dry
from superdj import onset_horizon as horizon
from superdj import onset_route as route
from superdj import onset_reciprocal as reciprocal
from superdj.resource_limits import limit_scope
from tools.review_deck_transport import pcm_id, read_lossless


def identity(value):
    raw = json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def unpack(plan):
    if (not isinstance(plan, dict) or set(plan) != {"schema", "rate", "a", "b"}
            or plan["schema"] != "dry-pair-clock-v1" or type(plan["rate"]) is not int
            or not 32000 <= plan["rate"] <= 192000):
        raise ValueError("Missing complete dry deck plan")
    positions = {}
    for key in "ab":
        spec = plan[key]
        lists = {"cells", "source_frames", "output_frames", "pins"}
        if (not isinstance(spec, dict) or set(spec) != {"source_pcm", "deck_pcm", *lists}
                or any(not isinstance(spec[k], list) for k in lists)
                or any(not isinstance(spec[k], str) or not re.fullmatch("[0-9a-f]{64}", spec[k])
                       for k in ("source_pcm", "deck_pcm"))):
            raise ValueError("Invalid dry deck clock or signal identity")
        rows = route.clock(spec["cells"], spec["source_frames"], spec["output_frames"])
        pins = list(map(route._integer, spec["pins"]))
        if pins != sorted(set(pins)) or not set(pins) <= set(range(len(rows))):
            raise ValueError("Invalid dry deck commitments")
        for i in pins:
            dry.checks.shifted_target(rows[i], True)
        positions[key] = rows
    if (plan["a"]["output_frames"] != plan["b"]["output_frames"] or
            any(plan["a"][k] == plan["b"][k] for k in ("source_pcm", "deck_pcm"))):
        raise ValueError("Expected distinct sources and decks with a common clock")
    return positions


def read_side(source, deck, spec, rows, rate):
    if (len(deck) != spec["output_frames"][-1] or len(source) < spec["source_frames"][-1]
            or pcm_id(source) != spec["source_pcm"] or pcm_id(deck) != spec["deck_pcm"]):
        raise ValueError("Wrong PCM or incomplete files")
    return dry.measure(source, deck, rows, rate)


def assemble(plan, records):
    rows = unpack(plan)
    if set(records) != {"a", "b"}:
        raise ValueError("Need both dry measurements")
    a, b = [(rows[k], records[k], plan[k]["pins"]) for k in "ab"]
    result = dry.assess(a, b, plan["rate"])
    result.update(clock_sha256=identity(plan), observations_sha256=identity(records))
    return result


def return_slots(rows, records, frames, rate):
    """Cover unresolved readings plus controls and every outlying direct measurement."""
    positives = 0
    size = round(rate*.112)
    for row, item in zip(rows, records, strict=True):
        if not item:
            continue
        kinds = {v[1] for v in item[0]}
        t = row["target"]
        if "edge" in kinds or min(row["source"], t, frames-t) < size:
            continue
        if kinds == {"direct"}:
            outlier = any(abs(v)*1000 > 3*rate for p in item[0] for v in p[2])
            if positives >= 2 and not outlier:
                continue
            positives += 1
        yield row["slot"]


def review(plan, inputs, *, detail=False, check_edges=False, check_returns=False):
    """Load one side at a time. Do not retain source or deck PCM."""
    rows = unpack(plan)
    if set(inputs) != {"a", "b"}:
        raise ValueError("Missing input pair")
    records, edges, returns = {}, {}, {}
    for key in "ab":
        source, deck, rate = read_lossless(*inputs[key], plan["rate"])
        records[key] = read_side(source, deck, plan[key], rows[key], rate)
        if check_edges:
            edges[key] = []
            for row, item in zip(rows[key], records[key], strict=True):
                if item is None or not horizon.boundary("isolated", item, rate):
                    continue
                proof = horizon.standalone(source, deck, row["source"], row["target"], rate)
                span = horizon.observation("isolated", item, proof, rate)
                offsets = route.residual(dry.checks.shifted_target(
                    row, row["slot"] in plan[key]["pins"]), span)
                edges[key].append(dict(slot=row["slot"], span=span, evidence=proof,
                                       verdict=dry._disposition(offsets, rate, 1)))
        if check_returns:
            returns[key] = []
            for slot in return_slots(rows[key], records[key], len(deck), rate):
                row = rows[key][slot]
                proof = reciprocal.measure(source, deck, row["source"], row["target"], rate)
                answer = reciprocal.compare(records[key][slot], proof, rate)
                returns[key].append(dict(slot=slot, result=answer, evidence=proof))
        del source, deck
    result = assemble(plan, records)
    if check_edges:
        result["supplementary"] = edges
    if check_returns:
        result["reciprocal"] = dict(advisory_only=True, cleared=False, lanes=returns)
    if detail:
        result["measurements"] = records
    return result


def run(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--detail", action="store_true")
    for key in "ab":
        cli.add_argument("--"+key, nargs=2, metavar=("SOURCE", "DECK"), type=Path, required=True)
    cli.add_argument("--check-edges", action="store_true")
    cli.add_argument("--check-returns", action="store_true", help="Repeat the search in both directions")
    args = cli.parse_args(argv)
    plan = json.loads(args.plan.read_text("utf-8-sig"))
    with limit_scope(native=True):
        report = review(plan, dict(a=args.a, b=args.b), detail=args.detail, check_edges=args.check_edges,
                        check_returns=args.check_returns)
    print(json.dumps(report, allow_nan=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
