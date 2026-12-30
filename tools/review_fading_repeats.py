"""Audit evenly spaced fading copies in the eight original recordings."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

from superdj import attack_echo
from superdj.resource_limits import limit_scope
from tools import review_phrase_response as phrase


RATE = phrase.contexts.RATE
SCHEMA = "fading-repeats/1"
PROOF = "953ea47e79c02dc15acb23ab2a37c1d295dc3c85962b2e917f2163811c11a244"
BANK = Path(__file__).with_name("pulse-fading-repeats-v1.json.gz")


def read_bank(path=BANK):
    blob = gzip.decompress(path.read_bytes())
    if hashlib.sha256(blob).hexdigest() != PROOF:
        raise ValueError("Changed fading repeat evidence")
    return json.loads(blob)


def _plans():
    records = json.loads(Path(phrase.__file__).with_name("pulse-pairs-v1.json").read_bytes())
    for key, case, rows in phrase._index():
        cells = records[key]
        guides = [row["guide"] for row in cells]
        anchors = []
        for i, row in enumerate(cells):
            for role, dt in row["sounds"]:
                if role == "rise" or role == "drums" and phrase._offset(row) is not None:
                    anchors.append([i, guides[i]+dt])
        unresolved = {4*(i-1) for i, group, _ in phrase.pairs(rows, case["meter"])
                      if group == "unresolved"}
        yield key, case, guides, sorted(anchors), unresolved


def measure(paths, ffmpeg):
    records = []
    for key, case, guides, anchors, _ in _plans():
        stereo = phrase.verified_stereo(key, case, paths, ffmpeg)
        records.append([key, case["sha256"], attack_echo.scan(stereo, guides, anchors, RATE)])
        del stereo
    return dict(schema=SCHEMA, inputs=phrase.PAIRS, rate=RATE, recordings=records)


def score(data, *, detail=False):
    if data["schema"] != SCHEMA or data["rate"] != RATE or data["inputs"] != phrase.PAIRS:
        raise ValueError("Incorrect clock or sources")
    tally, endings, unresolved, details = Counter(), set(), set(), []
    for plan, (key, digest, entries) in zip(_plans(), data["recordings"], strict=True):
        name, case, guides, anchors, targets = plan
        if key != name or digest != case["sha256"]:
            raise ValueError("Changed recording")
        result = attack_echo.score(guides, anchors, RATE, entries)
        tally.update(result["counts"])
        for row in result["details"]:
            index = row["slot"]+2*row["step"]
            if row["status"] == "fading_repeat":
                endings.add((key, index))
                if index in targets:
                    unresolved.add((key, index))
            if detail:
                details.append(dict(source=key, target=index, guide=guides[index],
                                    unresolved=index in targets, **row))
    return dict(counts=dict(tally), endings=len(endings), unresolved=sorted(map(list, unresolved)),
                searched=sum(tally.values()), details=details, advisory_only=True,
                playback_changed=False, cleared=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--detail", action="store_true")
    args = parser.parse_args()
    if args.sources:
        with limit_scope(native=True):
            bank = measure(json.loads(args.sources.read_text(encoding="utf-8-sig")), args.ffmpeg)
    else:
        bank = read_bank()
    print(json.dumps(score(bank, detail=args.detail), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
