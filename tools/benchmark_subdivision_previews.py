"""Cross-check each original deck preview without accepting a finished mix.

The archived protection lists come from measurements that predate both
the preview and the master readback. The second probe of a hidden front
is kept separate from the ordinary bright-front count.
"""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import gzip
import hashlib
import json
import math
from pathlib import Path

from superdj import onset_route as route
from superdj.attack_displacement import exact_projection
from superdj.attack_readback import _full_band
from superdj.resource_limits import limit_scope
from tools import benchmark_master_candidates as bright
from tools import benchmark_subdivision_path as baseline
from tools import preview_subdivisions as dry
from tools.benchmark_master_readback import _id
from tools.benchmark_source_controls import read_bank as sources
from tools.review_deck_transport import read_lossless


PROOF = "737320714853127e75b839b9c7b130ad4c4aa85fcc490e279a21db84c4386e83"


def read_bank():
    blob = gzip.decompress(Path(__file__).with_name("pulse-subdivision-preview-v1.json.gz").read_bytes())
    if hashlib.sha256(blob).hexdigest() != PROOF:
        raise ValueError("Changed preflight archive")
    return json.loads(blob)


def _identity(doc):
    value = json.dumps(doc, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(value.encode()).hexdigest()


def _clock(lane, observed, saved, previous):
    if (lane["sequence"], lane["side"]) != (saved["sequence"], saved["side"]):
        raise ValueError("Reordered preflight records")
    if previous and previous["before"] != observed["deck_pcm"]:
        raise ValueError("Incompatible input deck")
    deck = previous["after"] if previous else observed["deck_pcm"]
    grid = observed["output_frames"]
    contacts, protected = set(), set(observed["pins"])
    for i, row in enumerate(lane["cells"]):
        if row[6] or row[7] or row[8] or row[9] == "protected":
            protected.add(i)
        for offset in row[6]:
            at = grid[i]+offset-row[11]
            if 0 <= at < grid[-1]:
                contacts.add(at)
    if not protected <= set(saved["protected"]):
        raise ValueError("Removed original manual, multiple or verified contact")
    plan = {key: observed[key] for key in ("rate", "source_pcm", "cells",
                                          "source_frames", "output_frames")}
    plan.update(schema="preflight-subdivision-v1", protected=saved["protected"],
                contacts=sorted(contacts), deck_pcm=deck)
    dry.validate(plan)
    if _identity(plan) != saved["clock"]:
        raise ValueError("Changed protected beat, contact or input signal")
    return plan


def panels(data):
    if (data["schema"] != "subdivision-preview-bank-v1" or data["cleared"] is not False
            or data["baseline"] != baseline.PROOF or data["bright"] != bright.CANDIDATES):
        raise ValueError("Wrong provenance for dry trials")
    prior = {(v["sequence"], s): w for v in bright.read_candidates()
             for s, w in v["revisions"].items()}
    original = sources()
    signed = baseline.plans(baseline.read_bank())
    rows = iter(data["lanes"])
    for n, plans, _ in signed:
        for i, side in enumerate("ab"):
            saved = next(rows, None)
            if saved is None or (n, side) != (saved["sequence"], saved["side"]):
                raise ValueError("Missing or repeated lane")
            plan = _clock(original[2*(n-1)+i], plans[side], saved, prior.pop((n, side), None))
            yield n, side, plan, saved
    if next(rows, None) is not None or prior:
        raise ValueError("Extra measurements")


def _spectrum(w, rate):
    channels = w["channels"]
    if (len(channels) != 2 or len(w["raw"]) != 4 or
            any(len(row) != 4 or any(len(band) != 3 for band in row) for row in channels)):
        raise ValueError("Incomplete stereo spectrum")
    for channel in channels:
        for band in channel:
            for t, score, gap, strong in band:
                if (type(strong) is not bool or not math.isfinite(score+gap)
                        or abs(route._integer(t)) > round(.017*rate)
                        or (strong and (score < .65 or gap < .08
                                        or abs(t) == round(.017*rate)))):
                    raise ValueError("Invalid spectral probe")
    for t, score, gap, strong in w["raw"]:
        if (type(strong) is not bool or not math.isfinite(score+gap)
                or strong != (score >= .55 and gap >= .15)):
            raise ValueError("Invalid full-range vote")
    bands = [k for k in range(4) if all(_full_band(row[k]) for row in channels)]
    times = [v[0] for row in channels for band in row for v in band if v[3]]
    times.extend(v[0] for v in w["raw"] if v[3])
    if (len(bands) < 3 or w["bands"] != bands or not times or
            w["span"] != [min(times), max(times)] or (max(times)-min(times))*4000 > rate):
        raise ValueError("Inconsistent left or right channel")
    return set(bands)


def _aperture(w, row, plan):
    rate = plan["rate"]
    a, b = w["supplementary"]["before"], w["supplementary"]["after"]
    if (not w["supplementary"]["supplementary"] or a["front"] != b["front"]
            or abs(a["onset"]-row["grid"]) <= round(rate*.010)):
        raise ValueError("Unexpected additional bright contact")
    for image in (a, b):
        front = [image[k] for k in ("front", "onset", "match")]
        src, at, match = front
        if (abs(src-row["source"])*1000 > rate or abs(at-match)*4000 > rate
                or abs(at-row["target"]) > round(rate*.0095)):
            raise ValueError("Unrecognised additional arrival")
        shifts = [round(rate*s) for s in (0., -.0005, .0005, -.0015, .0015)]
        for expected, (actual, hit) in zip(shifts, image["probes"], strict=True):
            if actual != expected or hit[:3] != front or not hit[3] >= .78:
                raise ValueError("Different contact after moving the probe")
        motions = [round(rate*s) for s in (-.017, .017, -.0005, .0005)]
        for expected, (actual, hit) in zip(motions, image["controls"], strict=True):
            if (actual != expected or
                    (abs(expected)*1000 < rate and hit != [src, at+actual, match+actual]) or
                    (hit and min(abs(hit[1]-at), abs(hit[2]-match))*4000 <= rate)):
                raise ValueError("Failed displacement control")
    frames = (plan["source_frames"], plan["output_frames"])
    delta = exact_projection([(0, a["front"], "measured", True, None)], [row["grid"]], frames)[0]
    if list(delta) != w["supplementary"]["phase"]:
        raise ValueError("The recovered front has a different projected phase")
    for k, err in zip(("onset", "match"), w["supplementary"]["errors"], strict=True):
        expected = Fraction(b[k]-row["grid"])-Fraction(*delta)
        if (a[k]-b[k] != w["shift"] or Fraction(*err) != expected or abs(expected)*4000 > rate):
            raise ValueError("Supplementary front moved by a different amount")


def _edit(w, row, plan):
    rate, grid = plan["rate"], plan["output_frames"]
    slot, target = row["slot"], row["target"]
    lo, hi, shift = map(route._integer, (w["start"], w["stop"], w["shift"]))
    if (target != w["target"] or lo < (grid[slot-1]+grid[slot]+1)//2
            or hi > (grid[slot]+grid[slot+1])//2
            or min(target-lo, hi-1-target, target+shift-lo, hi-1-target-shift) < .034*rate
            or not abs(w["db"]) <= 1. or len(w["joins"]) != 2
            or not all(j["quality"]["passed"] for j in w["joins"])):
        raise ValueError("Unbounded edit or failed join")
    old, new = w["observed"], w["after"]
    if (len(w["votes"]) > 45 or
            not all(1 <= route._integer(k) <= 45 for _, k in w["votes"])):
        raise ValueError("Invalid delay multiplicities")
    delays = [route._integer(t) for t, count in w["votes"] for _ in range(count)]
    if (not 5 <= len(delays) <= 45 or sorted(delays)[len(delays)//2] != shift or
            old != [min(delays), max(delays)] or max(map(abs, route.residual(row, old)))*2000 > rate*19
            or min(map(abs, route.residual(row, old)))*4000 <= rate or new[1] < new[0]
            or (new[1]-new[0])*4000 > rate or max(map(abs, route.residual(row, new)))*4000 > rate):
        raise ValueError("Unproven timing correction")
    delays.extend(v["shift"] for v in w["witnesses"] if v["score"] >= .55 and v["gap"] >= .15)
    slopes = [v for v in w["witnesses"] if v["order"] == 1]
    if "spectral_before" in w:
        before, after = w["spectral_before"], w["spectral_after"]
        if not _spectrum(before, rate) <= _spectrum(after, rate):
            raise ValueError("Lost a measured frequency band")
        delays.extend(before["span"])
        seen = new+after["span"]+[v-shift for v in before["span"]]
        if ((max(seen)-min(seen))*4000 > rate or
                max(map(abs, route.residual(row, [min(seen), max(seen)])))*4000 > rate):
            raise ValueError("Frequency bands did not follow the correction")
    elif len(slopes) != 2 or not all(v["score"] >= .72 and v["gap"] >= .15 for v in slopes):
        raise ValueError("Insufficient independent slopes")
    if ((max(delays)-min(delays))*4000 > rate or
            max(map(abs, route.residual(row, [min(delays)-shift, max(delays)-shift])))*4000 > rate):
        raise ValueError("Conflicting preflight delays")
    if "supplementary" in w:
        _aperture(w, row, plan)


def verify(plan, item):
    report = item["preview"]
    rows = route.clock(plan["cells"], plan["source_frames"], plan["output_frames"])
    rate, repaired = plan["rate"], report["changed"]
    candidate = _id(item["candidate"])
    if (report["schema"] != "subdivision-preview-v1" or report["candidate_only"] is not True
            or report["cleared"] is not False or abs(report["db"]) > .1
            or not math.isfinite(report["attempted_db"]+report["db"])
            or (repaired and report["attempted_db"] != report["db"])
            or bool(repaired) != (candidate != plan["deck_pcm"])):
        raise ValueError("Inconsistent candidate or level")
    if item["report_sha"] != _identity(report):
        raise ValueError("Changed preflight measurements")
    protected = set(report["protected"])
    if (not protected >= set(plan["protected"]) or sorted(protected) != report["protected"]
            or not protected <= set(range(len(rows)))):
        raise ValueError("Changed deck protections")
    active = {r["slot"] for r in rows if r["slot"] and r["role"] == "drums"
              and r["status"] == "measured"}
    full = report.get("full_scale")
    if full is not None and (type(full) is not int or full <= 0 or repaired or report["db"] != 0.
                             or report["attempted_db"] != 0. or report.get("reverted")
                             or protected != set(plan["protected"])):
        raise ValueError("A full-scale deck cannot be edited")
    rejected = Counter()
    for slot, reason in report["refused"]:
        if (slot not in active or (reason == "protected") != (slot in protected)
                or not isinstance(reason, str) or not reason
                or (slot not in protected and (reason == "input_peak") != (full is not None))):
            raise ValueError("Inconsistent refusal record")
        rejected[reason] += 1
        active.remove(slot)
    if dict(rejected) != report["counts"]:
        raise ValueError("Inconsistent number of refusals")
    reverted = report.get("reverted", [])
    if reverted and (not report.get("unplanned_change") or repaired or report["db"] != 0.):
        raise ValueError("Inconsistent rollback")
    for entry in repaired+reverted:
        i = entry["slot"]
        if i not in active or i in protected:
            raise ValueError("Attempted to change an ineligible or already handled point")
        _edit(entry, rows[i], plan)
        guard = round(.015*rate)
        fixed = set(plan["contacts"])
        fixed.update(r["grid"] for r in rows if r["slot"] in protected or r["role"] != "drums")
        fixed.update(r["target"] for r in rows if r["slot"] != i and r["target"] is not None)
        if any(entry["start"]-guard < t < entry["stop"]+guard for t in fixed):
            raise ValueError("A patch crossed another contact")
        active.remove(i)
    if active:
        raise ValueError("Unaccounted drum events")
    return repaired


def _live(paths, plan, item):
    raw, deck, _ = read_lossless(Path(paths[plan["source_pcm"]]),
                                 Path(paths[plan["deck_pcm"]]), plan["rate"])
    _, result = dry.verify(raw, deck, plan, aperture=True, bands=True)
    for k in ("rate", "clock_sha256", "deck_pcm", "source_pcm", "check_aperture",
              "check_bands", "playback_changed", "requires_master_readback"):
        del result[k]
    candidate = result.pop("candidate_pcm")
    if (item["preview"].get("unplanned_change") or candidate != item["candidate"]
            or _identity(result) != item["report_sha"]):
        raise ValueError("Dry deck differs from the original preview")


def score(data, paths=None, *, details=False):
    totals, refused = Counter(), Counter()
    slots = [0]*4
    pairs, marks = [], []
    for n, side, plan, saved in panels(data):
        edits = verify(plan, saved)
        if paths is not None:
            _live(paths, plan, saved)
        totals.update(lanes=1, locked=len(plan["protected"]), contacts=len(plan["contacts"]),
                      affected_lanes=int(bool(edits)), edits=len(edits),
                      restored=len(saved["preview"].get("reverted", [])))
        refused.update(saved["preview"]["counts"])
        if edits and n not in pairs:
            pairs.append(n)
        for w in edits:
            slots[w["slot"] % 4] += 1
            totals["spectral"] += int("spectral_before" in w)
            totals["supplementary"] += int("supplementary" in w)
            if details:
                marks.append([n, side, w["slot"], w["observed"], w["shift"], w["after"]])
    return dict(cleared=False, requires_master_readback=True, totals=totals, pairs=pairs,
                refused=refused, subdivisions=slots, marks=marks)


def run(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--detail", action="store_true")
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--plan", nargs=2, metavar=("SEQUENCE", "SIDE"))
    group.add_argument("--paths", type=Path, help="Local lossless samples indexed by PCM digest")
    args = cli.parse_args(argv)
    bank = read_bank()
    if args.plan:
        seq, side = args.plan
        for n, s, plan, _ in panels(bank):
            if (str(n), s) == (seq, side):
                print(json.dumps(plan, allow_nan=False))
                return 0
        cli.error("Unknown pair or side")
    paths = json.loads(args.paths.read_text("utf-8-sig")) if args.paths else None
    with limit_scope(native=True):
        report = score(bank, paths=paths, details=args.detail)
    print(json.dumps(report, allow_nan=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
