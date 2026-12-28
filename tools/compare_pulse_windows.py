"""Compare two passes over the same clocks, without declaring a ground truth.

The default is the archived r7 to r16 comparison. For new measurements pass
a private JSON array of measurement() results. A changed, lost or added time
requires review, even when another window gains more observations.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path


BANK = Path(__file__).with_name("pulse-windows-v1.json")
DIGEST = "89f16448adb04b55665da33f24f96a39e4c6d798b6299ed53c517c439b533419"
RATE = 48000


def read_bank(path=BANK):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Changed window bank")
    return json.loads(data)


def measurement(source_sha256, meter, role, guides, frames):
    """Use absolute 48 kHz frame numbers. Unconfirmed entries must be None."""
    if (not isinstance(source_sha256, str) or len(source_sha256) != 64
            or any(c not in "0123456789abcdef" for c in source_sha256)):
        raise ValueError("Expected a lowercase SHA-256 file digest")
    if type(meter) is not int or meter not in (3, 4) or role not in ("head", "tail"):
        raise ValueError("Unexpected meter or role")
    guides, frames = list(guides), list(frames)
    if (not guides or len(guides) % (4*meter) or len(guides) != len(frames)
            or any(type(x) is not int or x < 0 for x in guides)
            or any(a >= b for a, b in zip(guides, guides[1:]))
            or any(f is not None and (type(f) is not int or f < 0) for f in frames)):
        raise ValueError("Expected complete bars and integer samples on the source clock")
    payload = json.dumps([source_sha256, RATE, meter, role, guides], separators=(",", ":"))
    return {"binding": hashlib.sha256(payload.encode("ascii")).hexdigest(),
            "offsets": [None if t is None else t-g for g, t in zip(guides, frames)]}


def _align(bank, candidate):
    if candidate is None:
        return {w["binding"]: w["r16"] for w in bank}
    lengths = {w["binding"]: len(w["r16"]) for w in bank}
    if len(lengths) != len(bank):
        raise ValueError("Duplicate reference clock")
    aligned = {}
    for row in candidate:
        key, values = row["binding"], row["offsets"]
        if key not in lengths or key in aligned:
            raise ValueError("Unexpected or duplicate source clock")
        if (not isinstance(values, list) or len(values) != lengths[key]
                or any(v is not None and type(v) is not int for v in values)):
            raise ValueError("Offsets must include every position in integer samples")
        aligned[key] = values
    if len(aligned) != len(bank):
        raise ValueError("Incomplete candidate batch")
    return aligned


def compare(bank, candidate=None, against=None, details=False):
    against = against or ("r7" if candidate is None else "r16")
    other = _align(bank, candidate)
    parts = [Counter() for _ in range(4)]
    families = defaultdict(Counter)
    changed = []
    for window in bank:
        left, right = window[against], other[window["binding"]]
        for i, (old, new) in enumerate(zip(left, right, strict=True)):
            if old is None:
                state = "empty" if new is None else "added"
            elif new is None:
                state = "lost"
            elif old == new:
                state = "exact"
            elif abs(new-old)*4000 <= RATE:
                state = "near"
            else:
                state = "moved"
            large = old is not None and new is not None and abs(new-old) > 144
            for group in (parts[i % 4], families[window["family"]]):
                group["positions"] += 1
                group["old"] += old is not None
                group["new"] += new is not None
                group[state] += 1
                group["over_3ms"] += large
            if details and state not in ("empty", "exact"):
                changed.append(dict(window=window["window"], slot=i, before=old, after=new, state=state))
    total = Counter()
    for row in parts:
        total.update(row)
    return dict(reference=DIGEST, rate=RATE, against=against, candidate="r16" if candidate is None else "local",
                windows=len(bank), tracks=len({w["track"] for w in bank}), total=total,
                parts=parts, families=dict(families), changed=changed,
                requires_review=any(total[k] for k in ("lost", "added", "near", "moved")))


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--against", choices=("r7", "r16"))
    parser.add_argument("--details", action="store_true", help="List all differences, including one sample")
    args = parser.parse_args(argv)
    local = json.loads(args.candidate.read_text("utf-8-sig")) if args.candidate else None
    if args.candidate and not isinstance(local, list):
        parser.error("Expected an array of local measurements")
    result = compare(read_bank(), local, args.against, args.details)
    print(json.dumps(result, sort_keys=True))
    return int(local is not None and result["requires_review"])


if __name__ == "__main__":
    raise SystemExit(run())
