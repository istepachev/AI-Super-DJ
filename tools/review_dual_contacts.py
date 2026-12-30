"""Reconcile a prior native stereo preview with the drum's stretched time.

Input positions count from zero and include the opening subdivision.
This command reports an experiment. It does not write or promote audio.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path

from superdj.onset_alignment import preview_alignment
from superdj.resource_limits import limit_scope
from tools import preview_subdivisions
from tools.review_deck_transport import pcm_id, read_lossless


def unpack(plan):
    fields = {"schema", "clock", "prior_pcm", "groups", "opposing", "slot"}
    if (not isinstance(plan, dict) or set(plan) != fields
            or plan["schema"] != "dual-contact-v1" or type(plan["slot"]) is not int):
        raise ValueError("Incomplete dual-contact request")
    clock = plan["clock"]
    preview_subdivisions.validate(clock)
    if not isinstance(plan["groups"], list) or not isinstance(plan["opposing"], list):
        raise ValueError("Expected arrays of observations")
    groups = {}
    for pair in plan["groups"]:
        if (not isinstance(pair, list) or len(pair) != 2 or type(pair[0]) is not int
                or not isinstance(pair[1], list) or not pair[1]
                or not all(type(v) is int for v in pair[1])
                or pair[0] in groups or len(set(pair[1])) != len(pair[1])):
            raise ValueError("Expected distinct sample groups")
        groups[pair[0]] = pair[1]
    bounds = []
    for value in plan["opposing"]:
        if (not isinstance(value, list) or len(value) != 2 or value[1] == 0
                or not all(type(v) is int for v in value) or value[1] < 0):
            raise ValueError("Expected exact opposing phase bounds")
        bounds.append(Fraction(*value))
    if (len(bounds) not in (0, 2) or bounds and bounds[0] > bounds[1]
            or plan["slot"] not in groups):
        raise ValueError("Invalid group or opposing interval")
    return clock, groups, tuple(bounds)


def verify(source, deck, prior, plan):
    clock, groups, intervals = unpack(plan)
    if (pcm_id(source) != clock["source_pcm"] or pcm_id(deck) != clock["deck_pcm"]
            or pcm_id(prior) != plan["prior_pcm"]):
        raise ValueError("Different source, deck or prior stereo preview")
    output, report = preview_alignment(
        source, deck, prior, clock["cells"], clock["source_frames"], clock["output_frames"],
        clock["rate"], slot=plan["slot"], groups=groups, other_errors=intervals,
        protected=clock["protected"], contacts=clock["contacts"])
    text = json.dumps(plan, sort_keys=True, separators=(",", ":"), allow_nan=False)
    report.update(plan_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                  source_pcm=clock["source_pcm"], deck_pcm=clock["deck_pcm"],
                  prior_pcm=plan["prior_pcm"], candidate_pcm=pcm_id(output),
                  playback_changed=False, requires_master_readback=True)
    return output, report


def run(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "deck", "preview", "plan"):
        cli.add_argument("--"+key, type=Path, required=True)
    args = cli.parse_args(argv)
    plan = json.loads(args.plan.read_text("utf-8-sig"))
    clock, _, _ = unpack(plan)
    with limit_scope(native=True):
        if args.preview.samefile(args.source):
            raise ValueError("Use a separate stereo preview")
        prior, duplicate, _ = read_lossless(args.preview, args.deck, clock["rate"])
        del duplicate
        source, deck, _ = read_lossless(args.source, args.deck, clock["rate"])
        _, report = verify(source, deck, prior, plan)
    print(json.dumps(report, allow_nan=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
