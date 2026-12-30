"""Audit signed transfer probes from three released programmes, offline.

The old test correlates a template at a nominal grid mark. A confident
correlation need not be a drum. In particular a sustained periodic note
can yield an alternative peak one or more cycles away. These observations
cannot establish onset recall, or justify automatically moving a deck.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re

PROOF = "76f0bedd80a0a1c878fd215486ab301931fa71714cad99f0403a9b94630853e7"
BANK = Path(__file__).with_name("pulse-album-probes-v1.json.gz")
RATE = 44100
BANDS = {"front": 550, "body": 400}


def require(ok, field):
    if not ok:
        raise ValueError(f"Invalid programme evidence ({field})")


def digest(value):
    require(isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value), "digest")


def read_bank(path=BANK):
    with gzip.open(path, "rb") as f:
        blob = f.read()
    require(hashlib.sha256(blob).hexdigest() == PROOF, "archive checksum")
    return json.loads(blob)


def _clock(ticks, end=None):
    require(len(ticks) > 1 and all(type(t) is int and t >= 0 for t in ticks)
            and all(a < b for a, b in zip(ticks, ticks[1:])), "clock")
    if end is not None:
        require(ticks[0] == 0 and ticks[-1] == end, "endpoints")


def check_lane(lane, y):
    digest(lane["source"])
    require(lane["meter"] in (3, 4) and lane["ratio"] in (0.5, 1, 1.5, 2), "meter")
    _clock(lane["x"])
    require(len(lane["x"]) == len(y), "number of guides")
    extra = lane["extra"]
    require((extra is not None) == (lane["ratio"] == 1.5), "ternary expansion")
    if extra is not None:
        xx, yy = extra
        _clock(xx)
        _clock(yy, y[-1])
        require(len(xx) == len(yy) > len(y) and xx[0] == lane["x"][0]
                and xx[-1] == lane["x"][-1] and set(y).issubset(yy), "ternary clock")
    count = len(y if extra is None else extra[1])
    last = 0
    for where, distance, strength in lane["pins"]:
        require(last < where < count - 1 and abs(distance) <= 515
                and 0.848 <= strength <= 1, "pin")
        last = where
    require(set(lane["probes"]) == set(BANDS), "bands")
    for band, bound in BANDS.items():
        last = 0
        for obs in lane["probes"][band]:
            require(len(obs) == 5 and all(type(x) is int for x in obs), "reading")
            slot, x, cc, z, mixed = obs
            require(last < slot < len(y) - 1 and max(abs(x), abs(z)) <= bound
                    and max(abs(cc), abs(mixed)) <= 1000, "probe range")
            last = slot


def members(data):
    require(data["rate"] == RATE and data["schema"] == "album-probes/1", "format")
    require([a["group"] for a in data["albums"]] == list("abc"), "albums")
    for album in data["albums"]:
        group = album["group"]
        part, chapter, end, last = 1, 0, 0, None
        for n, edge in enumerate(album["edges"], 1):
            if edge["part"] == part + 1:
                part, chapter, end = part + 1, -1, 0
            chapter += 1
            require(edge["i"] == n and edge["part"] == part and edge["chapter"] == chapter
                    and (edge["begin"] == 0 if chapter == 0 else edge["begin"] > end), "order")
            frames, pcm = album["parts"][part - 1]
            digest(pcm)
            digest(edge["pcm"])
            start, end = edge["begin"], edge["end"]
            require(start < end < frames, "part bounds")
            y = edge["y"]
            _clock(y, end - start)
            require((len(y) - 1) % 16 == 0, "subdivisions")
            check_lane(edge["a"], y)
            check_lane(edge["b"], y)
            require(last is None or last == edge["a"]["source"], "handoff continuity")
            last = edge["b"]["source"]
            yield group, edge
        require(part == len(album["parts"]), "part count")


def grade(frames):
    if frames is None:
        return "absent"
    if abs(frames) * 4000 <= RATE:
        return "within_250us"
    if abs(frames) * 1000 <= 3 * RATE:
        return "within_3ms"
    return "over_3ms"


def compare(dry, mix):
    # This keeps the original dual correlation gate for assessing the mix.
    # A missing second link never enters the success denominator.
    before, after = grade(dry), grade(mix)
    if dry is None:
        return "no_dry"
    if mix is None:
        return "unobserved_warning" if before == "over_3ms" else "no_mix"
    if after == "over_3ms":
        return "forecast" if before == after else "late"
    return "unsupported_warning" if before == "over_3ms" else "below_limit"


def values(probe):
    if probe is None or probe[1] < 660:
        return None, None
    d, _, m, cc = probe
    return d, m if cc >= 540 else None


def slots(edge, band):
    arrays = [{x[0]: x[1:] for x in edge[side]["probes"][band]} for side in "ab"]
    # The first nominal control has no complete left template. Keep its missing links.
    for k in range(len(edge["y"]) - 1):
        a, b = [values(row.get(k)) for row in arrays]
        yield k, "a", *a
        yield k, "b", *b
        yield k, "pair", *(v - u if u is not None and v is not None else None
                          for u, v in zip(a, b, strict=True))


def _summary():
    return {"dry": Counter(), "mix": Counter(), "forecast": Counter(),
            "late_by_slot": [0] * 4, "over_by_slot": [0] * 4}


def score(data, *, selected=False, detail=False):
    totals = defaultdict(_summary)
    meta, late = Counter(), []
    for group, edge in members(data):
        if selected and not edge["selection"]:
            continue
        meta["edges"] += 1
        meta["at_part_boundary"] += edge["begin"] == 0
        meta["selected"] += bool(edge["selection"])
        meta["ternary"] += "ternary" in edge["selection"]
        meta["positions"] += 2 * (len(edge["y"]) - 1)
        meta["pins"] += sum(len(edge[s]["pins"]) for s in "ab")
        seen, forecast = False, False
        for band in BANDS:
            for k, side, dry, mixed in slots(edge, band):
                what = "pair" if side == "pair" else "single"
                label = compare(dry, mixed)
                out = totals[f"{band}_{what}"]
                out["dry"][grade(dry)] += 1
                out["mix"][grade(mixed)] += 1
                out["forecast"][label] += 1
                if label in ("late", "forecast"):
                    seen = True
                    out["over_by_slot"][k % 4] += 1
                    if label == "late":
                        out["late_by_slot"][k % 4] += 1
                        if detail:
                            late.append([group, edge["i"], side, k, band, dry, mixed])
                if grade(dry) == "over_3ms":
                    forecast = True
        meta["any_warning"] += forecast
        meta["any_over"] += seen
        meta["any_over_without_warning"] += seen and not forecast
    return {"scope": meta, "totals": dict(totals), **({"late": late} if detail else {})}


def check_masters(data, files):
    """Files are locally supplied, keyed by PCM SHA. The timeline is one forward pass."""
    import soundfile as sf

    count = 0
    list(members(data))
    for album in data["albums"]:
        for n, (frames, pcm) in enumerate(album["parts"], 1):
            sha = hashlib.sha256()
            with sf.SoundFile(files[pcm]) as audio:
                require(audio.samplerate == RATE and audio.frames == frames and audio.channels == 2
                        and audio.subtype == "PCM_24", "audio format")

                def consume(stop, sub=None):
                    while audio.tell() < stop:
                        block = audio.read(min(524288, stop - audio.tell()), dtype="int32")
                        require(len(block) > 0, "unexpected EOF")
                        raw = block.astype("<i4", copy=False)
                        sha.update(raw)
                        if sub is not None:
                            sub.update(raw)
                    require(audio.tell() == stop, "position")

                for edge in album["edges"]:
                    if edge["part"] == n:
                        consume(edge["begin"])
                        sub = hashlib.sha256()
                        consume(edge["end"], sub)
                        require(sub.hexdigest() == edge["pcm"], "overlap checksum")
                        count += 1
                consume(frames)
                require(sha.hexdigest() == pcm, "part checksum")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selected", action="store_true", help="preselected 75 only")
    parser.add_argument("--detail", action="store_true")
    parser.add_argument("--masters", type=Path, help="local JSON mapping PCM SHA to FLAC")
    args = parser.parse_args()
    data = read_bank()
    out = score(data, selected=args.selected, detail=args.detail)
    if args.masters:
        paths = json.loads(args.masters.read_text(encoding="utf-8-sig"))
        out["all_verified_overlaps"] = check_masters(data, paths)
    print(json.dumps(out, sort_keys=True))


if __name__ == "__main__":
    main()
