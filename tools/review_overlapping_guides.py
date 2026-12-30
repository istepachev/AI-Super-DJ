"""Audit repeated measurements of the same original sample.

Report all individual disagreements. An alternative common to every crop
is useful for a listening queue only. It never replaces a primary time,
certifies a drum or repairs a missing result. One-subdivision differences
on the same guide are a separate clock problem, not an acoustic vote.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from superdj.pulse_consistency import common_observation
from superdj.storage_budget import validate_storage_path
from tools.compare_pulse_windows import RATE, read_bank
from tools.pulse_replay_inputs import CLOCKS, read_clocks
from tools.pulse_replay_report import _validate_controls, restore
from tools.replay_pulse_archive import _dump, _job, _load, pipeline_hash


LIMIT = 250 * RATE // 1_000_000


def _span(values):
    times = [v for v in values if v is not None]
    return max(times)-min(times) if times else None


def _category(span):
    if span is None:
        return "silent_or_unknown"
    if span == 0:
        return "same_sample"
    if span <= LIMIT:
        return "within_250us"
    return "above_3ms" if span*1000 > RATE*3 else "above_250us"


def _groups(clocks, bank, replay):
    grouped = defaultdict(list)
    for clock, base, current in zip(clocks, bank, replay, strict=True):
        name = clock["window"]
        if (base["window"] != name or base["binding"] != clock["binding"]
                or current["binding"] != clock["binding"]):
            raise ValueError("Wrong window identity")
        for i, (t, a, b) in enumerate(zip(clock["guides"], base["r16"],
                                         current["offsets"], strict=True)):
            if (type(t) is not int or t < 0 or
                    any(v is not None and (type(v) is not int or t+v < 0) for v in (a, b))):
                raise ValueError("Invalid source position")
            grouped[clock["source_sha256"], t].append((name, i, a, b))
    return grouped


def _alternatives(record, slot):
    row = record["rows"][slot]
    tested = {(i, t) for i, t, _, purpose in record["controls"]["tested"]
              if purpose == "additional"}
    unusable = {(i, t) for i, t, *_ in record["controls"]["alarms"]}
    values = []
    for hit in row.get("secondary_onsets", ()):
        t = hit["frame"]
        if (slot, t) not in tested or (slot, t) in unusable:
            continue
        samples = hit.get("trials") or []
        if (len(samples) < 3 or t not in samples or
                any(type(x) is not int or not 0 <= x < record["length"] for x in samples)
                or max(samples)-min(samples) > LIMIT):
            continue
        values.append([x-row["guide"] for x in (t, min(samples), max(samples))])
    return values


def gather(groups, clocks, reader):
    """Keep only controlled extra sounds in the affected clock rows."""
    wanted = defaultdict(list)
    for locations in groups.values():
        if len(locations) > 1 and any((_span([p[n] for p in locations]) or 0) > LIMIT
                                      for n in (2, 3)):
            for name, i, _, t in locations:
                wanted[name].append((i, t))
    result = []
    for item in clocks:
        name = item["window"]
        if name not in wanted:
            continue
        data = reader(item)
        _validate_controls(data)
        for i, t in sorted(wanted[name]):
            if data["result"]["offsets"][i] != t:
                raise ValueError("Incompatible primary measurement")
            for alternative in _alternatives(data, i):
                result.append([name, i, *alternative])
    return result


def _diagnose(t, cells, extra):
    if len({v[1] % 4 for v in cells}) != 1:
        return "subdivision_conflict"
    groups = []
    for name, slot, before, mark in cells:
        if mark is None:
            return "incomplete"
        choices = [(t+mark,)*3]
        for offset, lo, hi in extra.get((name, slot), []):
            choices.append((t+offset, t+lo, t+hi))
        groups.append(choices)
    return common_observation(groups, RATE)["status"]


def report(groups, additional=()):
    extras, used = defaultdict(list), set()
    for name, i, x, a, b in additional:
        if (any(type(n) is not int for n in (i, x, a, b)) or
                not a <= x <= b or b-a > LIMIT):
            raise ValueError("Invalid corroboration bounds")
        extras[name, i].append((x, a, b))
    source_sets = defaultdict(set)
    totals, original, current, status = Counter(), Counter(), Counter(), Counter()
    details = []
    for (source, t), locations in sorted(groups.items()):
        if len(locations) < 2:
            continue
        before, after = [[p[i] for p in locations] for i in (2, 3)]
        old, new = _span(before), _span(after)
        original[_category(old)] += 1
        current[_category(new)] += 1
        totals["overlapping"] += 1
        totals["partial_before"] += None in before and old is not None
        totals["partial_after"] += None in after and new is not None
        for key, width in [("before", old), ("after", new)]:
            if (width or 0) > LIMIT:
                totals[key] += 1
                source_sets[key].add(source)
                if width*1000 > RATE*3:
                    source_sets[key+"_above_3ms"].add(source)
        if max(old or 0, new or 0) <= LIMIT:
            continue
        for name, i, *_ in locations:
            used.add((name, i))
        if (new or 0) <= LIMIT and None in after:
            reason = "incomplete"
        elif (new or 0) <= LIMIT:
            reason = "now_consistent"
        else:
            reason = _diagnose(t, locations, extras)
        status[reason] += 1
        totals["lost_observations"] += sum(u is not None and v is None
                                            for u, v in zip(before, after))
        totals["introduced"] += (old or 0) <= LIMIT < (new or 0)
        details.append([source, t, old, new, reason, [list(v) for v in locations]])
    if set(extras)-used:
        raise ValueError("Unbound additional observation")
    details.sort(key=lambda q: (-(q[3] or 0), -(q[2] or 0), q[0], q[1]))
    return dict(schema=1, rate=RATE, limit=LIMIT, advisory_only=True, clocks=CLOCKS,
                totals=dict(totals), original=dict(original), current=dict(current),
                recordings={k: len(v) for k, v in source_sets.items()}, status=dict(status),
                measurements_sha256=hashlib.sha256(_dump(details)).hexdigest(), details=details)


def compare(delta=None, *, extra=(), manifest=None, checkpoints=None):
    clocks, bank = read_clocks(), read_bank()
    if delta is None:
        actual = [dict(binding=r["binding"], offsets=r["r16"]) for r in bank]
    else:
        actual = restore(bank, delta)
    groups = _groups(clocks, bank, actual)
    if manifest or checkpoints:
        if not (manifest and checkpoints and delta) or extra:
            raise ValueError("Need a replay and both local inputs")
        fp = pipeline_hash()
        items = json.loads(manifest.read_text("utf-8-sig"))
        if (delta["pipeline"] != fp or
                [{k: v for k, v in p.items() if k != "path"} for p in items] != clocks):
            raise ValueError("Replay, source manifest and analysis must match")

        def load(item):
            return _load(item, *_job(item, fp, checkpoints.resolve()))

        extra = gather(groups, items, load)
    result = report(groups, extra)
    result["additional"] = list(extra)
    result["replay"] = None if delta is None else delta["offsets_sha256"]
    return result


def run(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--checkpoints", type=Path)
    p.add_argument("--additional", type=Path, help="Compact extra observations from a previous run")
    p.add_argument("--save", type=Path, help="New diagnostic file in the local working tree")
    args = p.parse_args(argv)
    delta = json.loads(args.replay.read_bytes()) if args.replay else None
    supplement = json.loads(args.additional.read_bytes()) if args.additional else None
    if supplement is not None and (not delta or supplement["replay"] != delta["offsets_sha256"]):
        p.error("Use matching replay and extra observations")
    data = compare(delta, extra=supplement["additional"] if supplement else (),
                   manifest=args.manifest, checkpoints=args.checkpoints)
    if supplement is not None and data["measurements_sha256"] != supplement["measurements_sha256"]:
        raise ValueError("Disagreement matrix changed")
    if args.save:
        target = args.save.absolute()
        validate_storage_path(target)
        if target.resolve() != target:
            raise ValueError("Refuse redirected report")
        with target.open("xb") as f:
            f.write(_dump(data)+b"\n")
        if json.loads(target.read_bytes()) != data:
            raise OSError("Unverified disagreement matrix")
    print(json.dumps({k: v for k, v in data.items() if k not in ("additional", "details")},
                     sort_keys=True))
    return int(data["totals"].get("after", 0) > 0)


if __name__ == "__main__":
    raise SystemExit(run())
