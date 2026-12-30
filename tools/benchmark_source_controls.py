"""Replay each pre-stretch control with its actual captured inputs.

Target clocks include a closing edge. The terminal boundary is never used
as an observation. Historical filtered correlations are retained beside
the evidence, never as input to the control rule or proof of a hit.
"""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

from superdj.attack_anchors import propose
from tools.benchmark_deck_transport import BASE, cases
from tools.benchmark_master_readback import read_bank as masters

PROOF = "c56e9d4381723a0a4e19dfb02e57b95f594c59e022acc7896709dc0ee19d614d"


def read_bank():
    blob = gzip.decompress(Path(__file__).with_name("pulse-pre-warp-v1.json.gz").read_bytes())
    if hashlib.sha256(blob).hexdigest() != PROOF:
        raise ValueError("Changed source evidence")
    record = json.loads(blob)
    if (record["schema"] != "pre-warp-source-evidence-v1" or record["baseline"] != BASE
            or record["controls_are_evidence"] or record["cleared"]):
        raise ValueError("Wrong baseline for source controls")
    return record["lanes"]


def unpack(lane, stop):
    """Exclude the chosen control and all later observations from the inputs."""
    times, hits, choices = [], [], []
    for slot, p in enumerate(lane["cells"]):
        (guide, role, phase, primary, reason, method, others, clipped, collision, status, focus,
         change, selected, sharp, bass, earlier) = p
        event = dict(method=method, close_pair=collision, offset=primary) if method else None
        hits.append(dict(guide=guide, slot=slot, clipped=clipped, reason=reason,
                         frame=None if primary is None else guide+primary,
                         event=event, secondary_onsets=others))
        choices.append(dict(guide=guide, slot=slot, status=status,
                            first=None if focus is None else guide+focus))
        times.append(guide)
    times.append(stop)
    return times, hits, choices


def compare(lanes, prior, pairs):
    totals, reasons, decisions = Counter(), Counter(), Counter()
    roles = [Counter() for _ in range(4)]
    difficulties = []
    for lane, reference in zip(lanes, prior, strict=True):
        if (any(lane[key] != reference[key] for key in ("sequence", "side", "count", "capture"))
                or len(lane["cells"]) != lane["count"]):
            raise ValueError("Mismatched pre-warp control identifiers")
        n, side = lane["sequence"], lane["side"]
        pair = pairs[n-1]
        if pair["signature"] != reference["signature"]:
            raise ValueError("Mismatched source and render")
        recording = pair["lanes"][side]
        x, hits, choices = unpack(lane, recording["source_frames"][-1])
        rate = reference["rate"]
        report = propose(x, recording["output_frames"], hits, choices, rate)
        actual = {i: (move, method) for i, move, method in report["selected"]}
        decisions.update(report["counts"])
        totals["decks"] += 1
        for i, cell in enumerate(lane["cells"]):
            role = cell[1]
            roles[i % 4][role] += 1
            if role == "unconfirmed" and i % 4 == 0:
                reasons[cell[4]] += 1
            move, method = actual.get(i, (0, None))
            if ((move, method) != tuple(cell[11:13])
                    or report["source_frames"][i] != recording["source_frames"][i]):
                difficulties.append([n, side, i, move, cell[11], method, cell[12]])
            if method:
                if role != "drums" or move != cell[2] or move != cell[3] or cell[6] or cell[7] or cell[8]:
                    raise ValueError("A proposal must have a unique source and instrument")
                totals["selected"] += 1
                totals["exact_already"] += int(move == 0)
                totals["extra_repetition"] += int(abs(move)*1000 > (8 if i % 4 == 0 else 6)*rate)
    return dict(counts=dict(totals), roles=list(map(dict, roles)), advisory_only=True,
                missing_quarter_reasons=dict(reasons), decisions=dict(decisions), changed=difficulties)


def run():
    report = compare(read_bank(), cases()[0], masters())
    print(json.dumps(report, sort_keys=True))
    return int(bool(report["changed"]))


if __name__ == "__main__":
    raise SystemExit(run())
