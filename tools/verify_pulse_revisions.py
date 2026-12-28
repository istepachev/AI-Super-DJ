"""Verify frozen detector revisions and optionally a restored source directory."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

REFERENCE = Path(__file__).resolve().parents[1] / "references"
INDEX = REFERENCE / "pulse-history-v1.json"
INDEX_SHA256 = "778797df70dccfaa90436a5fff6a0bfb309ce5e2a9f2f38e12483b0bff3b4dd5"


def checked(path, expected):
    payload = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"Content differs in {path.name}")
    return payload


def manifest():
    data = json.loads(checked(INDEX, INDEX_SHA256))
    for entry in data["stages"].values():
        checked(REFERENCE / entry["patch"], entry["sha256"])
    return data


def verify_tree(entry, directory):
    for module, digest in entry["modules"].items():
        path = directory / "superdj" / (module + ".py")
        source = checked(path, digest)
        compile(source, path.name, "exec")
    return len(entry["modules"])


def run(argv=None):
    data = manifest()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", choices=sorted(data["stages"]))
    parser.add_argument("--tree", type=Path, help="Disposable checkout after applying exactly one patch")
    options = parser.parse_args(argv)
    if bool(options.revision) != bool(options.tree):
        parser.error("Use --revision and --tree together")
    if options.revision:
        count = verify_tree(data["stages"][options.revision], options.tree)
        print(f"Verified {count} detector modules for {options.revision}")
    else:
        print(f"Verified index and {len(data['stages'])} patches for base {data['base']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
