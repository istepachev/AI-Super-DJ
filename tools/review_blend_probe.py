"""Identify likely timing regressions before vocal repairs and mastering."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import soundfile as sf

from superdj import onset_foreground as screen
from superdj import onset_middle, onset_envelope
from superdj import onset_review as checks
from superdj import onset_route as route
from superdj.resource_limits import limit_scope
from superdj.resources import memory_policy
from tools import review_dry_pair as dry
from tools.review_deck_transport import pcm_id, read_lossless


def _check_plans(first, last):
    for plan in (first, last):
        dry.unpack(plan)
    if first["rate"] != last["rate"]:
        raise ValueError("Different rates")
    for s in "ab":
        if any(first[s][k] != last[s][k] for k in first[s] if k != "deck_pcm"):
            raise ValueError("Different source clocks, subdivisions or pins")


def _probe(plan, paths, voices, retention, middle_step=None, envelope=False):
    rows = dry.unpack(plan)
    rate = plan["rate"]
    count = plan["a"]["output_frames"][-1]
    memory = 8*sum(sf.info(paths[s][0]).frames for s in "ab")+384*count+128*1024**2
    if memory > memory_policy()["buffer_budget_bytes"]:
        raise ValueError("Requested excerpts exceed the audio buffer allowance")
    raw, decks = {}, {}
    for s in "ab":
        spec = plan[s]
        source, deck, _ = read_lossless(*paths[s], rate)
        if (len(deck) != count or len(source) < spec["source_frames"][-1]
                or pcm_id(source) != spec["source_pcm"] or pcm_id(deck) != spec["deck_pcm"]):
            raise ValueError("Wrong audio, length or phase")
        raw[s], decks[s] = source, deck
    layers = None
    if voices is not None:
        layers = read_lossless(*voices, rate)[:2]
    predict = onset_envelope.predict if envelope else screen.probe
    provisional, summary = predict(decks["a"], decks["b"], plan["a"]["output_frames"],
                                        rate, voices=layers, retention=retention)
    if middle_step is not None:
        del provisional
        options = onset_middle.specimens(decks["a"], decks["b"], plan["a"]["output_frames"], rate)
        provisional = next(y for k, y in options if k == middle_step)
        options.close()
        summary.update(middle_step=middle_step, balanced=bool(middle_step), forced=True)
    readings = {}
    for s, other in (("a", "b"), ("b", "a")):
        readings[s] = [
            checks.compact(route.follow(raw[s], decks[s], decks[other], provisional, w, rate), rate)
            if w["status"] == "measured" else None for w in rows[s]]
    summary.update(clock_sha256=dry.identity(plan), observations_sha256=dry.identity(readings),
                   voice_pcm=[pcm_id(layer) for layer in layers] if layers else None,
                   probe_pcm=pcm_id(provisional))
    return summary, readings


def compare(first, last, files, *, required, voices=(None, None), retention=.68,
            middle_step=None, envelope=False, detail=False):
    """Use exactly the same observation clocks and checks on both versions."""
    _check_plans(first, last)
    if len(voices) != 2 or (voices[0] is None) != (voices[1] is None):
        raise ValueError("Provide both foreground pairs or neither")
    if envelope and middle_step is not None:
        raise ValueError("Estimate the actual envelope separately from a forced middle step")
    if middle_step is not None:
        if type(middle_step) is not int or middle_step not in range(9):
            raise ValueError("Invalid middle step")
        if any(value is not None for value in voices) or retention != .68:
            raise ValueError("Test middle strength separately from foreground retention")
    if set(files) != {"a", "b"} or any(len(files[s]) != 3 for s in "ab"):
        raise ValueError("Need source, original and revised deck for both sides")
    stages = []
    for i, plan in enumerate((first, last)):
        paths = {s: (files[s][0], files[s][1+i]) for s in "ab"}
        stages.append(_probe(plan, paths, voices[i], retention, middle_step, envelope))
    (old, before), (new, after) = stages
    clock = {s: dict(first[s], rate=first["rate"]) for s in "ab"}
    result = screen.compare(clock, before, after, required=required)
    result.update(before=old, after=new, required=required)
    if detail:
        result.update(original=before, proposed=after)
    return result


def run(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after"):
        cli.add_argument("--"+name, type=Path, required=True)
        cli.add_argument("--"+name+"-voices", type=Path, nargs=2, metavar=("A", "B"))
    for s in "ab":
        cli.add_argument("--"+s, type=Path, nargs=3, required=True,
                         metavar=("SOURCE", "ORIGINAL", "REVISED"))
        cli.add_argument("--require-"+s, type=int, nargs="+", default=[])
    cli.add_argument("--retention", type=float, default=.68)
    cli.add_argument("--envelope", action="store_true",
                     help="Predict one voice exchange and the broad level change before mastering")
    cli.add_argument("--middle-step", type=int, choices=range(9),
                     help="Force middle band strength k/8 on bare decks (sensitivity test)")
    cli.add_argument("--detail", action="store_true")
    args = cli.parse_args(argv)
    first, last = (json.loads(p.read_text("utf-8-sig")) for p in (args.before, args.after))
    with limit_scope(native=True):
        report = compare(first, last, dict(a=args.a, b=args.b),
                         required=dict(a=args.require_a, b=args.require_b),
                         voices=(args.before_voices, args.after_voices),
                         retention=args.retention,
                         middle_step=args.middle_step, envelope=args.envelope, detail=args.detail)
    print(json.dumps(report, allow_nan=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
