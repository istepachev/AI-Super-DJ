"""Compare a strict replay with r16 and preserve every signed change.

The exported delta has no filenames, decoded samples, or absolute host paths.
A changed time and an unscored control both remain visible. Repeated clocks
in overlapping windows count once in the distinct-guide diagnostic only.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from superdj.storage_budget import validate_storage_path
from tools.compare_pulse_windows import RATE, compare, read_bank
from tools.pulse_replay_inputs import CLOCKS, read_clocks
from tools.replay_pulse_archive import _dump, _job, _load, extract, pipeline_hash


def _tag(value):
    if not isinstance(value, str) or re.fullmatch(r"[a-zA-Z0-9_+-]{1,72}", value) is None:
        raise ValueError("Invalid evidence label")
    return value


def _validate_controls(record):
    expected = Counter()
    for i, row in enumerate(record["rows"]):
        primary = (row.get("event") or {}).get("proof")
        proofs = list(row.get("secondary_onsets", ()))
        if isinstance(primary, dict) and "action" in primary:
            proofs.append(primary)
        for proof in proofs:
            kind = proof.get("validation", {}).get("method", "waveform")
            expected[i, proof["frame"], _tag(kind), _tag(proof["action"])] += 1
    controls = record["controls"]
    tested = Counter(tuple(a) for a in controls["tested"])
    skipped = Counter()
    for *key, why in controls["unscored"]:
        if why not in {"edge", "evidence"}:
            raise ValueError("Unrecognized missing control")
        skipped[tuple(key)] += 1
    if set(controls) != {"tested", "unscored", "alarms"} or tested+skipped != expected:
        raise ValueError("Incomplete controls")
    alerts = Counter(tuple(a) for a in controls["alarms"])
    for key, times in alerts.items():
        if key[-1] not in {-816, 816, -24, 24} or times > tested[key[:-1]]:
            raise ValueError("Unexpected displaced control")
    return controls


def _accompaniment(record):
    by_slot = {}
    for i, row in record["accompaniment"]:
        if (type(i) is not int or not 0 <= i < len(record["rows"]) or i in by_slot
                or i != row["slot"] or record["rows"][i].get("clipped")
                or record["result"]["offsets"][i] is not None
                or record["rows"][i]["guide"] != row["guide"]):
            raise ValueError("Mismatched instrumentation")
        evidence = row["evidence"]
        if (not evidence or not set(evidence) <= {"bass", "other"}
                or any(type(t) is not int or not 0 <= t < record["length"] for t in evidence.values())):
            raise ValueError("Invalid accompaniment")
        spread = max(evidence.values())-min(evidence.values())
        kind = ("competing_instruments" if spread*4000 > RATE else
                "bass" if "bass" in evidence else "other")
        if kind != row["kind"] or row["frame"] != evidence.get(kind):
            raise ValueError("Conflicting instrument evidence")
        by_slot[i] = kind
    return by_slot


def _breakdown(rows):
    counts = Counter()
    for old, new in rows:
        counts["guides"] += 1
        counts["was_observed"] += bool(old)
        counts["now_observed"] += bool(new)
        counts["missing_in_all_windows"] += not new
        counts["gained_in_any_window"] += not old and bool(new)
        counts["lost_from_all_windows"] += bool(old) and not new
        for name, offsets in (("old", old), ("new", new)):
            counts[name+"_conflict_250us"] += bool(offsets) and (max(offsets)-min(offsets))*4000 > RATE
    return dict(counts)


def report(bank, items, load_record, fingerprint):
    measured, flagged, excluded = [], [], []
    tests, unresolved, reasons = Counter(), Counter(), Counter()
    proof, sites, instruments = {}, {}, Counter()
    secondary = 0
    by_name = {s["window"]: s for s in items}
    if set(by_name) != {w["window"] for w in bank} or len(by_name) != len(items):
        raise ValueError("Incomplete or repeated replay clock")
    for w in bank:
        name = w["window"]
        item = by_name[name]
        r = load_record(item)
        if (r["window"] != name or item["binding"] != w["binding"] or
                extract(item, r["rows"], r["length"]) != r["result"]):
            raise ValueError("Wrong detector rows")
        measured.append(r["result"])
        controls, extra = _validate_controls(r), _accompaniment(r)
        secondary += sum(len(row.get("secondary_onsets", [])) for row in r["rows"])
        tested = set()
        for i, t, kind, action in controls["tested"]:
            tests[kind] += 1
            if action != "additional":
                tested.add(i)
        for i, t, kind, action, shift in controls["alarms"]:
            flagged.append([name, i, t-r["rows"][i]["guide"], kind, action, shift])
        for i, t, kind, action, why in controls["unscored"]:
            excluded.append([name, i, t-r["rows"][i]["guide"], kind, action, why])
        for i, (old, new) in enumerate(zip(w["r16"], r["result"]["offsets"], strict=True)):
            row = r["rows"][i]
            site = item["source_sha256"], item["guides"][i]
            if site not in sites:
                sites[site] = (set(), set())
            a, z = sites[site]
            if old is not None:
                a.add(old)
            if new is not None:
                z.add(new)
            else:
                why = "clipped" if row.get("clipped") else _tag(row.get("reason") or "none")
                unresolved[why] += 1
                instruments[extra.get(i, "none")] += 1
            if new != old:
                p = (row.get("event") or {}).get("proof")
                action = p.get("action") if isinstance(p, dict) else None
                reason = _tag(row.get("reason") or "none")
                reasons[reason] += 1
                proof[name, i] = [reason, _tag(action) if action else None, i in tested, extra.get(i)]
    summary = compare(bank, measured, details=True)
    changes = [[v["window"], v["slot"], v["before"], v["after"], v["state"],
                *proof[v["window"], v["slot"]]] for v in summary.pop("changed")]
    return dict(schema=1, pipeline=fingerprint, clocks=CLOCKS, summary=summary, changes=changes,
                unique=_breakdown(sites.values()), secondary=secondary,
                controls=dict(scored=dict(tests), shifts=4*sum(tests.values()), alarms=flagged,
                              unscored=excluded),
                missing=dict(reason=dict(unresolved), accompaniment=dict(instruments)),
                changed_reasons=dict(reasons), offsets_sha256=hashlib.sha256(_dump(measured)).hexdigest())


def restore(bank, delta):
    """Expand a portable delta. Never present added or moved results as r16."""
    if delta["schema"] != 1 or delta["clocks"] != CLOCKS:
        raise ValueError("Wrong replay version")
    rebuilt = {w["window"]: dict(binding=w["binding"], offsets=w["r16"][:]) for w in bank}
    sites = set()
    for name, i, before, after, state, reason, action, tested, kind in delta["changes"]:
        if (name not in rebuilt or type(i) is not int or (name, i) in sites
                or not 0 <= i < len(rebuilt[name]["offsets"])
                or rebuilt[name]["offsets"][i] != before or before == after):
            raise ValueError("Corrupt replay edit")
        sites.add((name, i))
        rebuilt[name]["offsets"][i] = after
    result = list(rebuilt.values())
    if hashlib.sha256(_dump(result)).hexdigest() != delta["offsets_sha256"]:
        raise ValueError("Replay did not reproduce every position")
    summary = compare(bank, result, details=True)
    changes = [[v[k] for k in ("window", "slot", "before", "after", "state")]
               for v in summary.pop("changed")]
    if summary != delta["summary"] or changes != [q[:5] for q in delta["changes"]]:
        raise ValueError("Inconsistent replay summary")
    return result


def build(manifest, directory):
    bank = read_bank()
    items = json.loads(manifest.read_text("utf-8-sig"))
    known = read_clocks()
    if ([{k: v for k, v in row.items() if k != "path"} for row in items] != known
            or any(not row.get("path") for row in items)):
        raise ValueError("Use the original manifest in clock order")
    fingerprint = pipeline_hash()

    def load(item):
        return _load(item, *_job(item, fingerprint, directory))

    delta = report(bank, items, load, fingerprint)
    restore(bank, delta)
    return delta


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("checkpoints", type=Path)
    parser.add_argument("--save", type=Path, help="New compact output inside the configured work tree")
    args = parser.parse_args(argv)
    delta = build(args.manifest, args.checkpoints.resolve())
    if args.save:
        dst = args.save.absolute()
        validate_storage_path(dst)
        if dst.resolve() != dst or not dst.parent.is_dir():
            raise ValueError("Invalid report destination")
        body = _dump(delta)+b"\n"
        with dst.open("xb") as f:
            f.write(body)
        if dst.read_bytes() != body:
            raise OSError("Unverified replay export")
    controls = delta["controls"]
    print(json.dumps(dict(total=delta["summary"]["total"], distinct=delta["unique"],
                          missing=delta["missing"], tests=controls["shifts"],
                          alarms=len(controls["alarms"]), unscored=len(controls["unscored"]),
                          changed=len(delta["changes"]), sha256=delta["offsets_sha256"]),
                     sort_keys=True))
    return int(bool(controls["alarms"] or controls["unscored"] or delta["summary"]["requires_review"]))


if __name__ == "__main__":
    raise SystemExit(run())
