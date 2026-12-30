"""Rebuild the blinded inspection-order benchmark from private receipt sets.

Only numerical pre-stretch features, grouping keys and per-beat failure
classes are exported. No audio, names, clock origins, paths, or local IDs.
The correspondence between the three groups is chronological. All repeated
attempts remain available and an extra distinct-context score is mandatory.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from superdj.attack_candidate import native_candidate_state
from superdj.pulse_risk import _features, inspection_order
from superdj.resource_limits import limit_scope, load_settings
from superdj.source_observability import required_bass_views
from superdj.storage_budget import validate_storage_path


_ROOTS = ("24288dac97480dd1c95a1e48773a3fe09efba10cd497280e8104af55f603da27",
          "33884b18ae0f11bf4b8b9a82d93f17998fba9e872b61788f48ebe595ee35a98f")


def _stamp(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     default=lambda n: n.item(), separators=(",", ":")).encode()).hexdigest()


def _checked(p, digest, *, packed=False):
    if p.is_symlink() or p.stat().st_size > 8_000_000:
        raise ValueError("Invalid source receipt")
    raw = p.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Changed source receipt")
    return json.loads(gzip.decompress(raw) if packed else raw)


def _records(root, register):
    root = root.resolve(strict=True)
    _checked(root/"adopted_records.json", register["origin"])
    folder = root/"native_deck_receipts"
    if folder.resolve(strict=True) != folder:
        raise ValueError("Redirected receipt directory")
    for key, digest in sorted(register["files"].items()):
        if not re.fullmatch(r"[a-f0-9]{64}(\.refused)?", key):
            raise ValueError("Invalid receipt ID")
        row = _checked(folder/(key+".json"), digest)
        if key.endswith(".refused"):
            if row["physical_signature"] != key[:-8]:
                raise ValueError("Inconsistent physical identity")
            track = row["identity"]
            data = row.get("evidence") or {}
            warp = data.get("warp")
            final = data.get("final_attack")
        else:
            clip = row["value"]["clip"]
            track = clip["id"]
            warp = clip.get("warp")
            final = ((warp or {}).get("post_render_transient_audit") or {}).get("final")
        rec = register["records"][track]
        if not rec.get("reused"):
            yield track, warp, final


def _side(warp, final, track, role, clock, features, order):
    # Only this step sees the outcome. The ordering was made above.
    state = native_candidate_state(warp, final)["roles"][role]
    losses = [d[1:] for d in state["missing_required_views"]]
    delays = [(d["beat"], d["view"], d["delay_seconds"]) for d in final["measured"]
              if d["role"] == role and abs(d["delay_seconds"]) > .0030000001]
    incoming = [p["source_seconds"] for p in clock]
    output = [p["output_seconds"] for p in clock]
    identity = _stamp([track, role, incoming, output, features])
    context = _stamp([identity, state["required_views"], losses, delays])
    n = len(features)
    classes = [0]*n
    for bit, problems in ((1, losses), (2, delays)):
        for i, *_ in problems:
            if type(i) is not int or not 1 <= i <= n:
                raise ValueError("Outcome outside evaluated clock")
            classes[i-1] |= bit
    return dict(first=order["inspect_first"], flags=classes, context=context)


def collect(index_paths, roots):
    first, other = [_checked(p, digest, packed=True) for p, digest in
                    zip(index_paths, _ROOTS, strict=True)]
    if other["parent"] != _ROOTS[0]:
        raise ValueError("Incompatible independent cohort")
    ledger = [first["pools"]["liza16"], first["pools"]["liza21"], other]
    fields, signals, sounds, attempts = [], {}, {}, []
    groups = []
    for k, (register, folder) in enumerate(zip(ledger, roots, strict=True)):
        receipted = active = 0
        ids = {}
        for track, warp, final in _records(folder, register):
            rec = register["records"][track]
            recording = ids.setdefault(rec["sha"], len(ids))
            receipted += 1
            if not warp or not final:
                continue
            for role, clock in (warp.get("input_output_beat_mapping") or {}).items():
                source = (warp.get("source_kick_alignment") or {}).get(role)
                if not source or len(clock) < 3:
                    continue
                bass = required_bass_views(source)
                order = inspection_order(source, clock, bass)
                if not order:
                    continue
                features = _features(source, clock, bass)
                if not fields:
                    fields = sorted(features[0])
                if not all(sorted(p) == fields for p in features):
                    raise ValueError("Unstable feature schema")
                numeric = [[p[name] for name in fields] for p in features]
                if not all(v is None or (type(v) in (float, int) and np.isfinite(v))
                           for row in numeric for v in row):
                    raise ValueError("Non-numeric input feature")
                stamp = _stamp(numeric)
                signals.setdefault(stamp, numeric)
                signal = sounds.setdefault(stamp, len(sounds))
                side = _side(warp, final, track, role, clock, features, order)
                attempts.append(dict(group=k, recording=recording, role=role, signal=signal, **side))
                active += 1
        groups.append(dict(receipts=receipted, tracks=len(ids), sides=active))
    return dict(schema=1, registers=list(_ROOTS), groups=groups, fields=fields,
                signals=list(signals.values()), attempts=attempts)


def run(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("registers", nargs=2, type=Path)
    cli.add_argument("--cohorts", nargs=3, type=Path, required=True)
    cli.add_argument("--save", type=Path, required=True)
    args = cli.parse_args(argv)
    dest = args.save.absolute()
    validate_storage_path(dest)
    if dest.resolve() != dest or dest.exists() or not load_settings().enabled:
        cli.error("Use a new report inside the configured working directory and enable resource limits")
    with limit_scope(native=True):
        data = collect(args.registers, args.cohorts)
    content = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()+b"\n"
    blob = gzip.compress(content, compresslevel=6, mtime=0)
    with dest.open("xb") as f:
        f.write(blob)
    if gzip.decompress(dest.read_bytes()) != content:
        raise OSError("Unverified benchmark")
    print(json.dumps(dict(groups=data["groups"], signals=len(data["signals"]),
                          bytes=len(blob), sha256=hashlib.sha256(content).hexdigest())))


if __name__ == "__main__":
    run()
