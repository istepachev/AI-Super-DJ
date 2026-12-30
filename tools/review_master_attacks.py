"""Audit a finished transition against its separate, time-stretched decks.

The clock is signed off before opening the master. Each row gives the real
source sample and the intended mix sample. Source times are absolute in the
prepared source, mix times relative to the beginning of the deck pair.
A hidden measurement is not a listening test or permission to edit audio.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from superdj.attack_readback import audit, measure
from superdj.resource_limits import limit_scope
from superdj.resources import memory_policy
from tools.review_deck_transport import pcm_id


def validate_manifest(clock):
    """Validate identities and the lossless interval, even when no events survived."""
    required = {"schema", "rate", "master_start", "frames", "source_pcm",
                "deck_pcm", "other_pcm", "mix_pcm", "points"}
    if (not isinstance(clock, dict) or set(clock) != required or
            clock["schema"] != "master-attack-clock-v1"):
        raise ValueError("Incomplete readback clock")
    for field in ("rate", "master_start", "frames"):
        if type(clock[field]) is not int or clock[field] < 0:
            raise ValueError("Invalid sample coordinates")
    if not 16000 <= clock["rate"] <= 192000 or not clock["frames"]:
        raise ValueError("Invalid readback range")
    if not isinstance(clock["points"], list):
        raise ValueError("Invalid source contacts")


def validate(clock):
    validate_manifest(clock)
    if not clock["points"]:
        raise ValueError("Supply the confirmed source contacts")
    last = -1
    for point in clock["points"]:
        if not (isinstance(point, list) and len(point) == 3 and
                all(type(p) is int and p >= 0 for p in point)
                and last < point[0] and point[2] < clock["frames"]):
            raise ValueError("Use unique increasing observation IDs and integer samples")
        last = point[0]


def read_inputs(paths, clock):
    """Read only the declared interval of the lossless master."""
    validate(clock)
    return read_interval(paths, clock)


def read_interval(paths, clock):
    """Also used by complete clocks with explicit empty source positions."""
    validate_manifest(clock)
    if len(paths) != 4 or any(p.samefile(q) for i, p in enumerate(paths) for q in paths[:i]):
        raise ValueError("Use four different files")
    with ExitStack() as stack:
        source, deck, other, master = files = [
            stack.enter_context(sf.SoundFile(path)) for path in paths]
        for stream in files:
            if (stream.samplerate != clock["rate"] or stream.channels != 2 or
                    stream.format not in {"WAV", "WAVEX", "RF64", "FLAC"} or
                    stream.subtype not in {"FLOAT", "PCM_16", "PCM_24"}):
                raise ValueError("Use lossless stereo at the recorded rate")
        frames, start = clock["frames"], clock["master_start"]
        if deck.frames != frames or other.frames != frames or start+frames > master.frames:
            raise ValueError("Invalid deck or mix span")
        if (source.frames+8*frames)*8 + 128*1024**2 > memory_policy()["buffer_budget_bytes"]:
            raise ValueError("Use a smaller prepared source and overlap for review")
        master.seek(start)
        return tuple(st.read(source.frames if st is source else frames, dtype="float32",
                             always_2d=True) for st in files)


def _error(span, rate):
    if span is None:
        return "absent"
    return "within" if max(map(abs, span))*4000 <= rate else "outside"


def review(source, deck, other, mixed, clock, *, inspect_eq=False):
    validate(clock)
    rate = clock["rate"]
    for field, a in zip(("source_pcm", "deck_pcm", "other_pcm", "mix_pcm"),
                         (source, deck, other, mixed), strict=True):
        if (not isinstance(a, np.ndarray) or a.ndim != 2 or a.shape[1] != 2 or
                a.dtype != np.float32 or not np.isfinite(a).all() or pcm_id(a) != clock[field]
                or field != "source_pcm" and len(a) != clock["frames"]):
            raise ValueError("Input differs from bound stereo samples")
    if (np.shares_memory(other, deck) or np.array_equal(other, deck) or
            np.array_equal(mixed, deck) or np.shares_memory(source, mixed)):
        raise ValueError("Need distinct sources, decks and recorded mix")
    rows = []
    quiet = np.zeros_like(deck)
    for i, at, target in clock["points"]:
        isolated = measure(source, deck, quiet, at, target, rate)
        probe = audit(source, mixed, other, at, target, rate)
        a, b = isolated["range"], probe["stable_range"]
        introduced = None if a is None or b is None else [b[0]-a[1], b[1]-a[0]]
        relative = measure(deck, mixed, other, target, target, rate) if b is None else None
        rows.append(dict(id=i, isolated=isolated, study=probe, deck_reference=relative,
                         deck_timing=_error(a, rate), master_timing=_error(b, rate),
                         additional_range=introduced, additional_timing=_error(introduced, rate)))
        if inspect_eq:
            from superdj.onset_sum import recheck_sum
            rows[-1]["equalizer_review"] = recheck_sum(source, mixed, other, at, target, rate)
    unresolved = [p["id"] for p in rows if any(p[k] != "within" for k in
                  ("deck_timing", "master_timing", "additional_timing"))]
    return dict(schema="master-attack-review-v1", clock=clock, advisory_only=True, cleared=False,
                measurements=rows, requires_review=unresolved)


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "deck", "other", "master", "clock"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--check-eq", action="store_true",
                        help="also fit the opposing EQ on flanks, without changing clearance")
    args = parser.parse_args(argv)
    clock = json.loads(args.clock.read_text("utf-8-sig"))
    with limit_scope(native=True):
        inputs = read_inputs((args.source, args.deck, args.other, args.master), clock)
        result = review(*inputs, clock, inspect_eq=args.check_eq)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return int(bool(result["requires_review"]))


if __name__ == "__main__":
    raise SystemExit(run())
