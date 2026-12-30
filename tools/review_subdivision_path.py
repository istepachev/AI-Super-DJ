"""Read every source event back from four local lossless signals, without exporting."""
import argparse
import json
from pathlib import Path

import numpy as np

from superdj import onset_horizon as horizon
from superdj import onset_review as checks
from superdj import onset_reciprocal as search, onset_reciprocal_mix as returned
from superdj import onset_route as route
from superdj.resource_limits import limit_scope
from tools.review_deck_transport import pcm_id
from tools.review_dry_pair import identity
from tools.review_master_attacks import read_interval, validate, validate_manifest


def unpack(plan):
    """Derive points before opening the master. Never infer a pin from output audio."""
    if not isinstance(plan, dict) or plan.get("schema") != "subdivision-path-v1":
        raise ValueError("Missing complete subdivision plan")
    names = ("source_frames", "output_frames", "cells", "pins")
    if any(not isinstance(plan.get(name), list) for name in names) or "points" in plan:
        raise ValueError("Provide the original source decisions and both clocks")
    positions = route.clock(plan["cells"], plan["source_frames"], plan["output_frames"])
    pins = list(map(route._integer, plan["pins"]))
    if sorted(set(pins)) != pins or any(not 0 <= i < len(positions) for i in pins):
        raise ValueError("Invalid locked positions")
    for i in pins:
        checks.shifted_target(positions[i], True)
    manifest = {k: v for k, v in plan.items() if k not in names}
    manifest.update(schema="master-attack-clock-v1",
                    points=[[r["slot"], r["source"], r["target"]] for r in positions
                            if r["status"] == "measured"])
    if manifest["points"]:
        validate(manifest)
    else:
        validate_manifest(manifest)
    if plan["rate"] < 32000 or plan["frames"] != plan["output_frames"][-1]:
        raise ValueError("Bad output clock or unsupported rate")
    return manifest, positions, set(pins)


def review(source, deck, other, master, plan, *, detail=False, check_edges=False, check_returns=False):
    manifest, rows, pins = unpack(plan)
    rate = manifest["rate"]
    for i, (signal, key) in enumerate(zip((source, deck, other, master),
                                         ("source_pcm", "deck_pcm", "other_pcm", "mix_pcm"))):
        if (not isinstance(signal, np.ndarray) or signal.ndim != 2 or signal.shape[1] != 2 or
                signal.dtype != np.float32 or not np.isfinite(signal).all() or
                (i and len(signal) != manifest["frames"]) or pcm_id(signal) != manifest[key]):
            raise ValueError("Input differs from bound stereo samples")
    if (np.array_equal(deck, other) or np.array_equal(master, deck) or
            np.shares_memory(master, source) or plan["source_frames"][-1] > len(source)):
        raise ValueError("Need distinct tracks with complete source frames")
    results = []
    for row in rows:
        proof = record = None
        if row["status"] == "measured":
            proof = route.follow(source, deck, other, master, row, rate)
            record = checks.compact(proof, rate)
        item = checks.describe(row, record, rate, row["slot"] in pins)
        if check_edges and record and any(horizon.boundary(k, r0, rate)
                                         for k, r0 in zip(("isolated", "master"), record[:2])):
            a, b = row["source"], row["target"]
            second = dict(isolated=horizon.standalone(source, deck, a, b, rate),
                          master=horizon.master(source, master, other, a, b, rate))
            note = horizon.supplement(row, record, second, rate, pin=row["slot"] in pins)
            item["supplementary"] = dict(note, evidence=second)
        if check_returns and record and item["signed"]["isolated"] is None:
            a, b = row["source"], row["target"]
            dry = search.measure(source, deck, a, b, rate)
            decision = search.compare(record[0], dry, rate)
            extra = dict(dry=dry)
            if decision["status"] in {"additional", "search_boundary"}:
                extra = returned.examine(source, deck, other, master, a, b, rate)
                if extra["dry"] != dry:
                    raise ValueError("Changed reciprocal dry reading")
                decision = returned.assess(row, record, extra, rate, pin=row["slot"] in pins)
            item["reciprocal"] = dict(result=decision, evidence=extra)
        item["proof"] = proof if detail else record
        results.append(item)
    requires = [r["slot"] for r in results if r["verdict"] != "within_250us"]
    return dict(schema="subdivision-path-readback-v1", advisory_only=True, cleared=False,
                rate=rate, rows=results, counts=checks.statistics(results), review=requires,
                clock_sha256=identity(plan), observations_sha256=identity([v["proof"] for v in results]))


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "deck", "other", "master", "clock"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--detail", action="store_true", help="include all correlation probes")
    parser.add_argument("--check-edges", action="store_true")
    parser.add_argument("--check-returns", action="store_true",
                        help="Check eligible reciprocal readings, including four absent-source tests")
    args = parser.parse_args(argv)
    plan = json.loads(args.clock.read_text("utf-8-sig"))
    manifest, _, _ = unpack(plan)
    with limit_scope(native=True):
        signals = read_interval((args.source, args.deck, args.other, args.master), manifest)
        result = review(*signals, plan, detail=args.detail, check_edges=args.check_edges,
                        check_returns=args.check_returns)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return int(bool(result["review"]))


if __name__ == "__main__":
    raise SystemExit(run())
