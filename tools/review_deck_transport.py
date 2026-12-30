"""Verify a prepared stereo source against one unmastered transition deck.

Inputs are separately prepared stereo PCM files and a signed-off clock. All
indices refer to interior cells, without a leading or trailing sentinel. The
first cell need not be a downbeat. Only explicitly nominated groups can move.
The default action is a report. A preview is never a replacement master.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from superdj.attack_transport import review_transport
from superdj.resource_limits import limit_scope
from superdj.resources import memory_policy
from superdj.storage_budget import WorkBudget, validate_storage_path, workstation_policy


def pcm_id(samples):
    return hashlib.sha256(np.ascontiguousarray(samples, dtype="<f4")).hexdigest()


def _clock(clock):
    required = {"schema", "source_pcm", "deck_pcm", "rate", "source_frames", "deck_frames",
                "groups", "protected"}
    if (not isinstance(clock, dict) or set(clock) != required
            or clock.get("schema") != "interior-clock-v1"):
        raise ValueError("Incomplete transition clock")
    for key in ("source_frames", "deck_frames", "groups", "protected"):
        if not isinstance(clock[key], list):
            raise ValueError("Expected arrays of sample evidence")
    groups = {}
    for entry in clock["groups"]:
        if not isinstance(entry, dict) or set(entry) != {"index", "marks"}:
            raise ValueError("Expected index and signed offsets")
        i = entry["index"]
        if type(i) is not int or i in groups or not isinstance(entry["marks"], list):
            raise ValueError("Invalid or duplicate group")
        groups[i] = entry["marks"]
    return groups


def verify(source, deck, rate, clock, *, method="translate"):
    from superdj.attack_preservation import review_native, review_combined
    from superdj.attack_components import review_components
    from superdj.attack_margin import review_margin
    engines = {"translate": review_transport, "native": review_native, "combined": review_combined,
               "components": review_components, "margin": review_margin}
    if method not in engines:
        raise ValueError("Unsupported transport method")
    groups = _clock(clock)
    if type(clock["rate"]) is not int or clock["rate"] != rate:
        raise ValueError("Clock sample rate differs")
    if clock["source_pcm"] != pcm_id(source) or clock["deck_pcm"] != pcm_id(deck):
        raise ValueError("Clock belongs to other PCM")
    preview, proof = engines[method](source, deck, clock["source_frames"],
                                      clock["deck_frames"], rate, groups,
                                      protected=clock["protected"])
    if len(proof["transferred"]) + len(proof["refused"]) != len(groups):
        raise ValueError("No decision for a requested group")
    proof.update(method=method, rate=rate, source_pcm=clock["source_pcm"], deck_pcm=clock["deck_pcm"],
                 candidate_pcm=pcm_id(preview),
                 clock_sha256=hashlib.sha256(json.dumps(clock, sort_keys=True,
                                             separators=(",", ":"), allow_nan=False).encode()).hexdigest(),
                 preview_written=False)
    return preview, proof


def write_preview(target, preview, rate, proof):
    if (not proof["transferred"] or proof["refused"] or not proof["candidate_only"]
            or proof["cleared"] or proof["candidate_pcm"] != pcm_id(preview)
            or proof["rate"] != rate):
        raise ValueError("Preview missing a complete verified transfer")
    policy = workstation_policy()
    root = policy.get("storage_root")
    if not root or not policy.get("storage_max_gb"):
        raise ValueError("Configure local working storage for previews")
    target = target.absolute()
    validate_storage_path(target, policy=policy)
    if (target.suffix.lower() != ".wav" or target.resolve() != target
            or not target.parent.is_dir() or target.exists() or target.is_symlink()):
        raise ValueError("Use a new WAV in an existing local work folder")
    WorkBudget(int(policy["storage_max_gb"]*10**9), [Path(root)]).check(preview.nbytes+65536)
    # Exclusive even if a concurrent run used the same output name.
    with target.open("xb") as file:
        sf.write(file, preview, rate, format="WAV", subtype="FLOAT")
    with sf.SoundFile(target) as saved:
        if ((saved.samplerate, saved.frames, saved.channels, saved.subtype)
                != (rate, len(preview), 2, "FLOAT")
                or pcm_id(saved.read(dtype="float32", always_2d=True)) != proof["candidate_pcm"]):
            raise OSError("Preview PCM readback failed")
    proof["preview_written"] = True


def read_pair(source, output, clock):
    """Read two complete lossless files. The caller limits the processing scope."""
    _clock(clock)
    return read_lossless(source, output, clock["rate"])


def read_lossless(source, output, rate):
    """Load a bound source and unmastered transition deck at the original rate."""
    if source.samefile(output):
        raise ValueError("Use a source and a separate deck")
    with sf.SoundFile(source) as raw, sf.SoundFile(output) as deck:
        for item in (raw, deck):
            if (item.channels != 2 or item.samplerate != rate
                    or item.format not in {"WAV", "WAVEX", "FLAC", "RF64"}
                    or item.subtype not in {"FLOAT", "PCM_16", "PCM_24"}):
                raise ValueError("Use lossless stereo files at the measured rate")
        estimate = (raw.frames+8*deck.frames)*8 + 128*1024**2
        if estimate > memory_policy()["buffer_budget_bytes"]:
            raise ValueError("A shorter unmastered deck is needed for review")
        x, y = [s.read(dtype="float32", always_2d=True) for s in (raw, deck)]
        if len(x) != raw.frames or len(y) != deck.frames:
            raise ValueError("Incomplete input")
        return x, y, raw.samplerate


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--deck", type=Path, required=True)
    parser.add_argument("--clock", type=Path, required=True)
    parser.add_argument("--method", choices=("translate", "native", "combined", "components", "margin"),
                        default="translate", help="Native preservation requires prepared unwarped stereo")
    parser.add_argument("--preview", type=Path, help="New FLOAT WAV under the working root")
    args = parser.parse_args(argv)
    clock = json.loads(args.clock.read_text("utf-8-sig"))
    with limit_scope(native=True):
        x, y, rate = read_pair(args.source, args.deck, clock)
        preview, proof = verify(x, y, rate, clock, method=args.method)
        if args.preview and proof["transferred"] and not proof["refused"]:
            write_preview(args.preview, preview, clock["rate"], proof)
    print(json.dumps(proof, allow_nan=False, sort_keys=True))
    return int(bool(proof["refused"]) or bool(args.preview and not proof["preview_written"]))


if __name__ == "__main__":
    raise SystemExit(run())
