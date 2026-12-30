"""Audit repeated 4 to 10 ms source contacts, without changing onset roles."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from superdj import attack_short_match as short
from superdj.resource_limits import limit_scope
from tools import review_phrase_response as phrase


RATE = phrase.contexts.RATE
SCHEMA = "short-source-links-v1"
PROOF = "4b090cd1558759f789bdf7269a8d0bc05206fd498793fcbc9b3ae6cab2e41f66"


def read_bank():
    blob = gzip.decompress(Path(__file__).with_name("pulse-short-links-v1.json.gz").read_bytes())
    if hashlib.sha256(blob).hexdigest() != PROOF:
        raise ValueError("Changed source evidence")
    return json.loads(blob)


def _plans():
    data = json.loads(Path(phrase.__file__).with_name("pulse-pairs-v1.json").read_bytes())
    for key, case, rows in phrase._index():
        bank = data[key]
        planned = []
        for i, group, _ in phrase.pairs(rows, case["meter"]):
            k = 4*(i-1)
            guide = bank[k]["guide"]
            width = min(abs(guide-bank[h]["guide"]) for h in (k-1, k+1)
                        if 0 <= h < len(bank))
            refs = []
            for slot, other in enumerate(bank):
                # Search one bar on either side. Never use the target or
                # its two neighbours as a measuring stick.
                if not 2 <= abs(slot-k) <= 4*case["meter"]:
                    continue
                for role, dt in other["sounds"]:
                    if role == "rise" or role == "drums" and phrase._offset(other) is not None:
                        refs.append([slot, role, other["guide"]+dt])
            planned.append((i, group, guide, width, refs, phrase._offset(rows[i-1])))
        yield key, case, planned


def measure(paths, ffmpeg):
    recordings = []
    for key, case, planned in _plans():
        digest = case["sha256"]
        path = Path(paths[digest])
        if not path.is_absolute() or phrase.contexts.content_hash(path) != digest:
            raise ValueError("Unverified audio for "+key)
        cmd = phrase.contexts.audio._command(path, RATE, 2, ffmpeg)+["pipe:1"]
        pcm = np.frombuffer(subprocess.check_output(
            cmd, timeout=180, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)),
            dtype="<f4").reshape(-1, 2)
        for start, stop, reserved, *_ in case["crops"]:
            if phrase.contexts._pcm_digest(pcm[start:stop]) != reserved:
                raise ValueError("Decoded audio changed")
        rows = []
        for i, group, guide, width, refs, _ in planned:
            links = [[ref, short.observe(pcm, guide, width, ref[2], RATE)] for ref in refs]
            rows.append([i, group, guide, width, links])
        recordings.append([key, digest, rows])
        del pcm
    return dict(schema=SCHEMA, rate=RATE, inputs=phrase.PAIRS, recordings=recordings)


def score(data, *, detail=False):
    if (data["schema"] != SCHEMA or data["rate"] != RATE or data["inputs"] != phrase.PAIRS):
        raise ValueError("Incompatible input")
    groups, links, known, reports, controls = {}, Counter(), Counter(), [], Counter()
    by_source = {}
    for (key, case, planned), (name, digest, rows) in zip(_plans(), data["recordings"], strict=True):
        if name != key or digest != case["sha256"]:
            raise ValueError("Wrong audio recording or order")
        for (i, group, guide, width, refs, existing), record in zip(planned, rows, strict=True):
            if record[:4] != [i, group, guide, width]:
                raise ValueError("Wrong time or position")
            options = []
            for ref, (source, observations) in zip(refs, record[4], strict=True):
                if ref != source:
                    raise ValueError("Changed reference")
                result = short.verify(observations, width, RATE)
                links[result["status"]] += 1
                if result["status"] in ("refused", "repeated"):
                    controls["readings"] += len(observations)-1
                    for kind, step in result["failed"]:
                        controls[kind] += 1
                options.append(dict(result, reference=source[:2]))
            decision = short.arbitrate(options, RATE)
            groups.setdefault(group, Counter())[decision["status"]] += 1
            if decision["status"] == "recurrent_contact" and existing is not None:
                diff = abs(existing-decision["offset"])
                band = ("exact" if diff == 0 else "within_250us" if diff*4000 <= RATE
                        else "within_3ms" if diff*1000 <= 3*RATE else "different")
                known[band] += 1
                origins = sorted({v["reference"][1] for v in options if v["status"] == "repeated"})
                by_source.setdefault("+".join(origins), Counter())[band] += 1
            if detail:
                reports.append([key, i, group, existing, decision, [
                    v for v in options if v["status"] in ("partial", "refused", "repeated")]])
    return dict(groups=groups, links=links, controls=controls, previous_drums=known, by_source=by_source,
                cases=reports, approved=False)


def run(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--sources", type=Path)
    cli.add_argument("--ffmpeg", default="ffmpeg")
    cli.add_argument("--detail", action="store_true")
    cli.add_argument("--measurements", action="store_true")
    args = cli.parse_args(argv)
    if args.sources:
        paths = json.loads(args.sources.read_text("utf-8-sig"))
        with limit_scope(native=True):
            data = measure(paths, args.ffmpeg)
    else:
        data = read_bank()
    report = score(data, detail=args.detail)
    print(json.dumps(data if args.measurements else report,
                     allow_nan=False, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
