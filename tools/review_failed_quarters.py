"""Restore all four two-deck reviews and optionally remeasure weak passages.

Each saved row corresponds to one source slot on one deck. The archived
quarter gaps and their follow-up measurements are distinct from the current
relative-phase test. Neither a test tone nor a missing attack is synthesized.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from superdj.attack_recurrence import repeated_phase
from superdj.pulse_cycle import texture_phase
from superdj.resource_limits import limit_scope
from tools.benchmark_landmarks import RATE, _decode, read_cases


DIGEST = "650557fdae14e7d71a3e9bb8cbf013fae29a51e69ce388e6a8f82ac8ad979b95"


def read_pairs():
    path = Path(__file__).with_name("pulse-pairs-v1.json")
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Archived positions changed")
    return json.loads(data)


def _tight(r):
    samples = [offset for name, offset in r["sounds"]]
    return bool(samples and (max(samples)-min(samples))*4000 <= RATE)


def _check_archive(bank, cases):
    if set(bank) != {f"orig{i}{deck}" for i in range(1, 5) for deck in "AB"}:
        raise ValueError("Missing or repeated deck")
    for key, rows in bank.items():
        ticks = cases[key]["ticks"]
        if len(ticks) != len(rows) or len(ticks) % 16:
            raise ValueError("Missing subdivisions")
        for i, row in enumerate(rows):
            stamps = [lag for kind, lag in row["sounds"] if kind == "drums"]
            if ((row["kind"] == "drums") != bool(stamps) or
                    (stamps and (len(stamps) != 1 or row["votes"] < 4 or
                                 row["phase"] != "stable" or row["agreement"] not in
                                 ("same_sample", "within_250us")))):
                raise ValueError("Conflicting drum assignment")
            # The projects and the archived panel generator used different
            # rounding for some internal subdivisions. Preserve both clocks.
            if abs(row["guide"]-ticks[i]) > 1 or (i % 4 and row["gap"]):
                raise ValueError("Lost source clock")
            if any(ok != (first == 50 and more == 20)
                   for _, _, ok, first, more in row.get("rechecks", [])):
                raise ValueError("Incorrect stereo control count")


def summarize(bank, cases):
    _check_archive(bank, cases)
    total = Counter()
    parts, decks = [], []
    for i in range(1, 5):
        a, b = [bank[f"orig{i}{role}"] for role in "AB"]
        original = Counter()
        joint = [0]*4
        for n, (left, right) in enumerate(zip(a, b, strict=True)):
            if left["project_us"] != right["project_us"]:
                raise ValueError("Different project times")
            drum_pair = left["kind"] == right["kind"] == "drums"
            joint[n % 4] += drum_pair
            if not (left["gap"] or right["gap"]):
                continue
            original["quarters"] += 1
            original["both_missing"] += left["gap"] and right["gap"]
            original["both_drums"] += drum_pair
            original["both_sounds"] += bool(left["sounds"] and right["sounds"])
            original["both_unambiguous"] += _tight(left) and _tight(right)
            for role, row in zip("AB", (left, right)):
                if not row["gap"]:
                    continue
                original["deck_gaps"] += 1
                category = ("drums" if row["kind"] == "drums" else
                            "other" if row["sounds"] else "no_onset")
                original[category] += 1
                checks = row.get("rechecks", [])
                original["subsequent_stereo_probes"] += len(checks)
                original["subsequent_stereo_passed"] += sum(ok for _, _, ok, _, _ in checks)
                original["subsequent_stereo_slots"] += any(ok for _, _, ok, _, _ in checks)
                decks.append(dict(deck=f"orig{i}{role}", slot=n, quarter=1+n//4,
                                  status=category, **row))
        parts.append(dict(pair=i, total_quarters=len(a)//4, both_drums_by_subdivision=joint,
                          original_gaps=dict(original)))
        total.update(original)
    return dict(pairs=parts, original_gaps=dict(total), decks=decks)


def phase_reviews(bank, cases, paths, ffmpeg):
    for key, rows in sorted(bank.items()):
        selected = [i//4 for i, row in enumerate(rows) if row["gap"] and not row["sounds"]]
        if not selected:
            continue
        spec = cases[key]
        digest = spec["sha256"]
        if digest not in paths:
            raise ValueError("Missing local source for "+key)
        stereo = _decode(Path(paths[digest]), digest, spec["pcm"], ffmpeg)
        q = [row["guide"] for row in rows[::4]]
        old = texture_phase(stereo, q, RATE, beats_per_bar=4, examine=selected)
        new = repeated_phase(stereo, q, RATE, beats_per_bar=4, verify=True, examine=selected)
        scored = [hit for hit in new["links"] if hit["lag"] is not None]
        available = {hit[side] for hit in scored for side in ("first", "second")}
        prior = {p["beat"] for p in old["positions"] if p["matches"]}
        unknown = set(selected)
        result = dict(quarters=[v+1 for v in selected], prior=[v+1 for v in sorted(prior)],
                      verified=[v+1 for v in sorted(unknown & available)],
                      no_verified_phase=[v+1 for v in sorted(unknown-available)],
                      kept=len(prior & available), intervals=len(scored),
                      continuous=sum(p["status"] == "continuous" for p in scored),
                      examined=new["examined"], candidates=len(new["links"]))
        yield key, result, new


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, help="Local SHA-256 to filename map for the 33 missing attacks")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--details", action="store_true", help="Include the deck records and all measured lags")
    args = parser.parse_args(argv)
    cases = {s["key"]: s for s in read_cases()}
    bank = read_pairs()
    result = summarize(bank, cases)
    if not args.details:
        del result["decks"]
    if args.sources:
        paths = json.loads(args.sources.read_text("utf-8-sig"))
        with limit_scope(native=True):
            result["relative_only"] = {
                k: dict(summary=t, report=p) if args.details else t
                for k, t, p in phase_reviews(bank, cases, paths, args.ffmpeg)}
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
