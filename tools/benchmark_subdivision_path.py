"""Score each observed event on its original signed route. No playback clearance.

The default report requires no private audio. An emitted plan can be
passed directly to tools.review_subdivision_path with four local files.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re

from superdj import onset_review as checks
from tools import benchmark_deck_transport as transfer
from tools import benchmark_master_readback as masters
from tools import benchmark_source_controls as sources
from tools import review_subdivision_path as audit

PROOF = "0a93de7bd270dffae6e087e132b7e3e36ee41c391bcc055ece1bd4ab317b4532"
NAME = "pulse-subdivision-path-v1.json.gz"


def read_bank():
    blob = gzip.decompress(Path(__file__).with_name(NAME).read_bytes())
    if hashlib.sha256(blob).hexdigest() != PROOF:
        raise ValueError("Changed signed subdivision readback")
    return json.loads(blob)


def _identity(p):
    return p["sequence"], p["side"]


def clock(pair, lane, prior, mixed):
    n, side = _identity(lane)
    raw = pair["lanes"][side]
    opposite = pair["lanes"]["b" if side == "a" else "a"]
    if (n != pair["sequence"] or _identity(prior) != (n, side)
            or prior["capture"] != lane["capture"] or prior["signature"] != pair["signature"]
            or lane["count"] != len(lane["cells"]) or prior["count"] != lane["count"]
            or pair["frames"] != prior["samples"] or not re.fullmatch("[0-9a-f]{64}", mixed)):
        raise ValueError("Source, measured deck and master are not the same transition")
    cells = [[p[0], p[1], p[2], p[11]] for p in lane["cells"]]
    pins = []
    # Only the independently committed direct lock may change the intent.
    # No measured output offset, master or summary is used in this decision.
    for i, original, _, target, kind, guards, role, offset, *_ in prior["points"]:
        if kind != "direct":
            continue
        if (role != "drums" or "d" not in guards or offset is None or
                offset != cells[i][2] or original-target != offset-cells[i][3]):
            raise ValueError("Direct intent differs from the pre-existing source decision")
        pins.append(i)
    return dict(schema="subdivision-path-v1", rate=prior["rate"], master_start=pair["start"],
                frames=pair["frames"], source_pcm=raw["source"], deck_pcm=raw["deck"],
                other_pcm=opposite["deck"], mix_pcm=mixed, source_frames=raw["source_frames"],
                output_frames=raw["output_frames"], cells=cells, pins=pins)


def plans(data):
    if (data["schema"] != "subdivision-path-bank-v1" or data["cleared"] is not False
            or data["original"] != sources.PROOF or data["master"] != masters.PROOF
            or data["transfer"] != transfer.BASE or len(data["pipeline"]) != 4
            or not all(re.fullmatch("[0-9a-f]{64}", k) for k in data["pipeline"])):
        raise ValueError("Wrong provenance for subdivision readback")
    old, _ = transfer.cases()
    events = sources.read_bank()
    pairs = masters.read_bank()
    if len(events) != len(old) or len(events) != 2*len(pairs):
        raise ValueError("Incomplete pair bank")
    for n, (pair, item) in enumerate(zip(pairs, data["pairs"], strict=True), 1):
        if (n != item["sequence"] or item["pcm"] != pair["pcm"] or
                set(item["lanes"]) != {"a", "b"}):
            raise ValueError("Changed transition order or master")
        result = {}
        for j, side in enumerate("ab"):
            h = 2*(n-1)+j
            if _identity(events[h]) != (n, side):
                raise ValueError("Reordered deck evidence")
            result[side] = clock(pair, events[h], old[h], item["mixed"])
        yield n, result, item["lanes"]


def score(data, *, details=False):
    totals, count, grade, nominal = (Counter() for _ in range(4))
    verdicts, roles, dual = (Counter() for _ in range(3))
    steps = [Counter() for _ in range(4)]
    exceptions = []
    for n, plan, ledgers in plans(data):
        totals["transitions"] += 1
        sides = {}
        for side in "ab":
            meta, rows, locked = audit.unpack(plan[side])
            totals["locked"] += len(locked)
            rate = meta["rate"]
            if plan["a"]["rate"] != rate:
                raise ValueError("Incompatible rates")
            sides[side] = []
            for row, record in zip(rows, ledgers[side], strict=True):
                i = row["slot"]
                v = checks.describe(row, record, rate, i in locked)
                sides[side].append(v)
                count[row["status"]] += 1
                roles[row["role"]] += 1
                if row["status"] != "measured":
                    continue
                totals["probes"] += 15
                for _, negatives in record:
                    totals["absent"] += len(negatives)
                    totals["false"] += sum(x[1] is not None for x in negatives)
                grade[v["master"]["vs_grid"]] += 1
                nominal[v["vs_stretch"]] += 1
                verdicts[v["verdict"]] += 1
                steps[i % 4][v["verdict"]] += 1
                if details and v["verdict"] != "within_250us":
                    exceptions.append(dict(sequence=n, side=side, **v))
        joint = checks.compare(sides["a"], sides["b"], rate)
        dual.update(w["verdict"] for w in joint)
        if details:
            exceptions.extend(dict(sequence=n, side="b-a", **w) for w in joint
                              if w["verdict"] != "within_250us")
    return dict(advisory_only=True, cleared=False, totals=totals, coverage=count, roles=roles,
                nominal=nominal, master_grid=grade, agreement=verdicts, subdivisions=steps,
                pairs=dual, exceptions=exceptions)


def run(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--detail", action="store_true")
    cli.add_argument("--plan", nargs=2, metavar=("SEQUENCE", "SIDE"),
                     help="emit the input clock for one transition and side a or b")
    args = cli.parse_args(argv)
    bank = read_bank()
    if args.plan:
        seq, side = args.plan
        if not seq.isdigit() or side not in ("a", "b"):
            cli.error("Use a positive transition number and side a or b")
        for n, pair, _ in plans(bank):
            if n == int(seq):
                audit.unpack(pair[side])
                print(json.dumps(pair[side], allow_nan=False))
                return 0
        cli.error("Unknown transition")
    result = score(bank, details=args.detail)
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(bool(result["totals"]["false"]))


if __name__ == "__main__":
    raise SystemExit(run())
