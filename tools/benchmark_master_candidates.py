"""Recheck measured post-limiter candidates against the frozen masters.

No saved set is modified. Each changed transition was rendered twice with
the same level automation, separation, limiter history and dither position.
The original render had to match the decoded release samples. A candidate
is a listening experiment, not clearance for export. The other transitions
retain their original measurements and are not counted as new renders.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path

from tools.benchmark_deck_transport import TRIALS, cases
from tools.benchmark_master_readback import PROOF, _id, _targets, judge, read_bank


CANDIDATES = "d58b6087db05becabefa6314c743839d54cf05d386ee3b51d96cc9a3ec0b3cf1"


def read_candidates():
    raw = gzip.decompress(Path(__file__).with_name("pulse-candidate-readback-v1.json.gz").read_bytes())
    if hashlib.sha256(raw).hexdigest() != CANDIDATES:
        raise ValueError("Changed stereo candidate archive")
    packet = json.loads(raw)
    if (packet["schema"] != "candidate-readback-v1" or packet["baseline"] != PROOF
            or packet["trials"] != TRIALS or packet["cleared"] is not False):
        raise ValueError("Incompatible readback measurements")
    return packet["pairs"]


def _check_mix(pair, sample):
    # This first archive contains only pairs with adaptive mid energy applied.
    if any(sample[stage]["balanced_mid"] is not True for stage in ("original", "candidate")):
        raise ValueError("Missing adaptive mid energy in the original stereo study")
    return matched_mix(pair, sample)


def matched_mix(pair, sample):
    """Check all gates and require the same choice of adaptive mid energy.

    balanced_mid records whether the optional treatment was applied.
    The energy, handoff, impulse and vocal gates are independent of it.
    """
    if (pair["signature"] != sample["signature"] or pair["model"] != sample["model"]
            or sample["backend"] != "cuda" or pair["sequence"] != sample["sequence"]
            or set(sample["readback"]) != {"a", "b"}
            or not set(sample["revisions"]) <= {"a", "b"} or not sample["revisions"]):
        raise ValueError("Different source transition")
    bef, aft = sample["original"], sample["candidate"]
    if (type(bef["balanced_mid"]) is not bool or bef["balanced_mid"] is not aft["balanced_mid"]
            or bef["pcm"]["pcm"] != pair["pcm"] or bef["profile"] != aft["profile"]
            or bef["beats"] != aft["beats"] or bef["sha"] == aft["sha"]
            or bef["pcm"]["pcm"] == aft["pcm"]["pcm"]):
        raise ValueError("The original decoded render or mix identity changed")
    for take in (bef, aft):
        pcm = take["pcm"]
        for key in (take["sha"], pcm["pcm"], take["profile"]):
            _id(key)
        if (take["frames"] != pair["frames"] or pcm["compared"] is not (take is bef)
                or not 0 <= pcm["peak"] < 2**31 or not 0 <= take["end_error"] < .000025
                or not 0 < take["norm"] < math.inf or not 0 < take["peak"] < math.inf
                or not 0 <= pcm["reduction"] < math.inf
                or take["all_checks"] is not True
                or not all(take[k]["passed"] is True for k in
                           ("energy", "physical_handoff", "voice_audit", "impulse"))):
            raise ValueError("Failed candidate render or handoff")
    delta = 20*math.log10(aft["norm"]/bef["norm"])
    if abs(delta) >= .5:
        raise ValueError("Candidate level mismatch")
    return delta


def _margin(proof, track, slot, point, rate):
    """Three auxiliary centres must agree. Keep the missing ordinary offset."""
    standard = proof["standard_after"]
    phase, before = point[1:3]
    x, y = track["source_frames"][slot], track["output_frames"][slot]
    sign = 1 if phase > 0 else -1
    pilot, half = sign*round(rate*.001), sign*round(rate*.0005)
    if (proof["method"] != "paired_margin" or proof["index"]+1 != slot
            or proof["ordinary_observation"] is not False or proof["phase"] != phase
            or proof["output_phase"] != before or standard["offset"] is not None
            or standard["method"] != "unobserved" or standard["correlation"] != 1.
            or standard["matched_offset"] != phase or standard["source_front"] != x+phase
            or not round(.01*rate) < abs(phase) <= round(.0105*rate)
            or not abs(proof["gain_db"]) <= 1.):
        raise ValueError("The aperture witness cannot supply an ordinary vote")
    for sample, centre in zip(proof["after"], (pilot, pilot-half, pilot+half), strict=True):
        row = sample["row"]
        if (sample["absolute_frame"] != x+phase or sample["observed"] != y+phase
                or sample["centre"] != centre or row["source_front"] != x+phase
                or row["offset"] != phase-centre or row["method"] != "bright"
                or row["matched_offset"] != row["offset"] or row["correlation"] != 1.):
            raise ValueError("Paired probe moved to a different sample")


def _revisions(lane, track, edit, trial, counts):
    if not edit:
        if trial and trial["combined"]["moved"]:
            raise ValueError("Missing controlled revision")
        return {}
    if (not trial or edit["source"] != track["source"] or edit["before"] != track["deck"]
            or _id(edit["after"]) == edit["before"] or trial["source"] != edit["source"]
            or trial["deck"] != edit["before"] or trial["intent"] != lane["signature"]):
        raise ValueError("Wrong revision inputs")
    previous = trial["combined"]["moved"]
    ordinary = edit["moved"]
    if ordinary[:len(previous)] != previous:
        raise ValueError("Lost a previously measured transfer")
    expanded = edit.get("expanded", {})
    if not expanded and previous == ordinary and edit["after"] != trial["combined"]["pcm"]:
        raise ValueError("Mismatched stereo trial")
    points = {p[0]: p for p in lane["points"]}
    if len(points) != edit["count"]+len(expanded):
        raise ValueError("Lost ordinary observations")
    moved = {}
    rate = lane["rate"]

    def add(slot, decision, kind):
        if slot in moved or slot not in points:
            raise ValueError("Missing or repeated revision index")
        point = points[slot]
        if (point[1:4] != decision or point[1] != point[3] or point[5] or point[-1]
                or point[4] != "native" or point[6] != "drums" or point[7] is None):
            raise ValueError("Changed target, protected or unidentified attack")
        moved[slot] = point[1]
        counts[kind] += 1

    for j, (slot, *decision) in enumerate(ordinary):
        kind = "combined" if j < len(previous) else "components"
        if (abs(decision[2]-decision[1])*4000 <= rate) != (kind == "components"):
            raise ValueError("Unexpected revision type")
        add(slot, decision, kind)
    for k, proof in expanded.items():
        slot = int(k)
        add(slot, [proof["phase"], proof["output_phase"], proof["phase"]], "margin")
        _margin(proof, track, slot, points[slot], rate)
    if not moved:
        raise ValueError("Empty revision")
    return moved


def review(baseline, lanes, trials, candidates, *, details=False):
    """All before and after comparisons use the same target and time base."""
    before, after, edits, changes = (Counter() for _ in range(4))
    flags, levels = [], []
    revisions = {v["sequence"]: v for v in candidates}
    selected = {(v["sequence"], v["side"]): v for v in trials}
    if (len(revisions) != len(candidates) or len(selected) != len(trials)
            or len(lanes) != 2*len(baseline)):
        raise ValueError("Repeated or incomplete input measurements")
    for i, pair in enumerate(baseline, 1):
        replacement = revisions.pop(i, None)
        if replacement is not None:
            levels.append(_check_mix(pair, replacement))
        for index, side in enumerate("ab"):
            track, lane = pair["lanes"][side], lanes[2*(i-1)+index]
            if ((lane["sequence"], lane["side"], lane["signature"], lane["samples"]) !=
                    (i, side, pair["signature"], pair["frames"]) or pair["sequence"] != i):
                raise ValueError("Different order or prior measurement")
            change = replacement["revisions"].get(side) if replacement else None
            moved = _revisions(lane, track, change, selected.pop((i, side), None), edits)
            rate = lane["rate"]
            rows = replacement["readback"][side] if replacement else track["records"]
            for (slot, old_lag, row), new in zip(_targets(lane, track), rows, strict=True):
                if any(row[k] != new[k] for k in ("source", "target", "slot")):
                    raise ValueError("New readback used another clock")
                b = judge(row, old_lag, rate, before)
                a = judge(new, 0 if slot in moved else old_lag, rate, after)
                changes[b+"->"+a] += 1
                if slot in moved:
                    edits["observed_within"] += a == "within"
                    edits["observed_exact"] += new["study"]["stable_range"] == [0, 0]
                if a != "within" and details:
                    flags.append([i, side, slot, b, a, row["study"]["stable_range"],
                                  new["study"]["stable_range"]])
    if revisions or selected or not levels:
        raise ValueError("Missing or unexpected transitions")
    return dict(cleared=False, rendered_pairs=len(levels), worst_level_db=max(map(abs, levels)),
                changes=dict(changes), edits=dict(edits), before=dict(before),
                after=dict(after), outside=flags)


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args(argv)
    result = review(read_bank(), *cases(), read_candidates(), details=args.details)
    print(json.dumps(result, indent=2))
    t = result["after"]
    lost = sum(v for k, v in result["changes"].items() if k.startswith("within->")
               and k != "within->within")
    return int(bool(lost or t.get("alarms") or t.get("different_from_deck") or t.get("over_3ms")))


if __name__ == "__main__":
    raise SystemExit(run())
