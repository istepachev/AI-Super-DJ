"""Recreate the private r16 replay manifest from portable sample clocks.

Supply a JSON mapping of lowercase SHA-256 file digests to authorized local
audio files. No directory scan, network access or file name guessing. The
decoder and the separator independently verify the PCM during actual replay.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from itertools import accumulate
import json
from pathlib import Path

from superdj.history import content_hash
from superdj.storage_budget import validate_storage_path
from tools.compare_pulse_windows import read_bank
from tools.replay_pulse_archive import validate_manifest


CLOCKS = "a0881d9fdb3298bdcaf1dbb294115203fc7cbc417d73ec3be51d81101d012ff0"


def read_clocks():
    path = Path(__file__).with_name("pulse-replay-clocks-v1.json")
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != CLOCKS:
        raise ValueError("Unexpected replay clock file")
    bank = read_bank()
    bindings = {r["window"]: r["binding"] for r in bank}
    items = json.loads(data)
    for row in items:
        if set(row) != {"window", "source_sha256", "meter", "role", "lo", "stop",
                        "separate_clip", "source_pcm", "drums_pcm", "clock"}:
            raise ValueError("Unknown public clock data")
        row["guides"] = list(accumulate(row.pop("clock")))
        row["binding"] = bindings[row["window"]]
    return validate_manifest(items, bank)


def bind(rows, paths):
    if not isinstance(paths, dict):
        raise ValueError("Expected a mapping from SHA-256 to local audio files")
    checked = {}
    missing = {p["source_sha256"] for p in rows}-paths.keys()
    if missing:
        raise ValueError(f"{len(missing)} local recordings unavailable, first {min(missing)}")
    output = []
    for row in rows:
        digest = row["source_sha256"]
        if digest not in checked:
            local = paths[digest]
            if not isinstance(local, str) or not Path(local).is_absolute():
                raise ValueError("Local source map requires absolute filenames")
            src = Path(local).resolve(strict=True)
            if not src.is_file() or content_hash(src) != digest:
                raise ValueError("Wrong audio recording for "+row["window"])
            checked[digest] = str(src)
        output.append(dict(row, path=checked[digest]))
    return output


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args(argv)
    if (args.sources is None) != (args.manifest is None):
        parser.error("Provide --sources and --manifest together")
    rows = read_clocks()
    songs = {r["source_sha256"] for r in rows}
    stats = dict(windows=len(rows), recordings=len(songs),
                 positions=sum(len(r["guides"]) for r in rows),
                 meters=Counter(r["meter"] for r in rows), audio_checked=False)
    if args.sources is not None:
        out = args.manifest.absolute()
        validate_storage_path(out)
        if out.resolve() != out or out.exists() or not out.parent.is_dir():
            raise ValueError("Choose a new private manifest in an existing work folder")
        local = bind(rows, json.loads(args.sources.read_text("utf-8-sig")))
        with out.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(local, f, ensure_ascii=False)
        if json.loads(out.read_text("utf-8")) != local:
            raise OSError("Manifest readback failure")
        stats["audio_checked"] = True
    print(json.dumps(stats, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
