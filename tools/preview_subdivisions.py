"""Audit an unmastered deck, including the three positions inside every beat.

No master, opposing deck, target labels or finished timing decisions are
needed. The two local PCM files must match the signed preflight manifest.
The command emits evidence only. Call verify() for an in-memory copy.
"""
import argparse
import hashlib
import json
from pathlib import Path

from superdj import onset_transport
from superdj.resource_limits import limit_scope
from tools.review_deck_transport import pcm_id, read_lossless


def validate(plan):
    fields = ("source_frames", "output_frames", "cells", "protected", "contacts")
    if (not isinstance(plan, dict)
            or set(plan) != {"schema", "source_pcm", "deck_pcm", "rate", *fields}
            or plan["schema"] != "preflight-subdivision-v1"
            or type(plan["rate"]) is not int or not 32000 <= plan["rate"] <= 192000
            or not all(isinstance(plan[k], list) for k in fields)):
        raise ValueError("Incomplete preflight clock")
    for k in ("protected", "contacts"):
        values = plan[k]
        if not all(type(v) is int for v in values) or sorted(set(values)) != values:
            raise ValueError("Expected sorted, distinct integer guards")
    for w in plan["cells"]:
        if not isinstance(w, list) or len(w) != 4:
            raise ValueError("Expected one observation record per source slot")


def verify(source, deck, plan, *, aperture=False, bands=False):
    validate(plan)
    if pcm_id(source) != plan["source_pcm"] or pcm_id(deck) != plan["deck_pcm"]:
        raise ValueError("Source or deck does not match this clock")
    output, report = onset_transport.preview(
        source, deck, plan["cells"], plan["source_frames"], plan["output_frames"], plan["rate"],
        protected=plan["protected"], contacts=plan["contacts"],
        check_aperture=aperture, check_bands=bands)
    encoded = json.dumps(plan, sort_keys=True, separators=(",", ":"), allow_nan=False)
    report.update(clock_sha256=hashlib.sha256(encoded.encode()).hexdigest(),
                  source_pcm=plan["source_pcm"], deck_pcm=plan["deck_pcm"], rate=plan["rate"],
                  candidate_pcm=pcm_id(output), check_aperture=aperture, check_bands=bands,
                  playback_changed=False, requires_master_readback=True)
    return output, report


def run(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "deck", "clock"):
        cli.add_argument("--"+name, type=Path, required=True)
    cli.add_argument("--aperture", action="store_true", help="probe hidden contacts on both decks")
    cli.add_argument("--bands", action="store_true", help="repeat weak derivative checks per channel")
    args = cli.parse_args(argv)
    plan = json.loads(args.clock.read_text("utf-8-sig"))
    validate(plan)
    with limit_scope(native=True):
        raw, rendered, _ = read_lossless(args.source, args.deck, plan["rate"])
        _, report = verify(raw, rendered, plan, aperture=args.aperture, bands=args.bands)
    print(json.dumps(report, allow_nan=False, sort_keys=True))
    return int(any(why not in {"protected", "already_aligned"}
                   for _, why in report["refused"]))


if __name__ == "__main__":
    raise SystemExit(run())
