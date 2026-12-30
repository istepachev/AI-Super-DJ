"""Repeat native stereo interventions without embedding the recordings.

Run with an authorized local SHA-256 to filename map. The target clock,
reference passages and every old failure are frozen. A newly withheld
measurement cannot erase a mandatory case from the denominator.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from superdj import audio
from superdj.history import content_hash
from superdj.pulse_bass_tap import _assigned
from superdj.pulse_texture import _prepare
from superdj.pulse_texture_direction import find_repeats
from superdj.pulse_texture_probes import _sample, _trials
from superdj.resource_limits import limit_scope


RATE = 48000
BANK = "e7288bb4635fd0e99362fbc8a8a75c61bd81be7f0d0954bfd593bd0c3ba5c45d"


def read_cases():
    data = Path(__file__).with_name("pulse-landmarks-v1.json").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != BANK:
        raise ValueError("Reference panels changed")
    return json.loads(data)


def _decode(path, expected, pcm, ffmpeg):
    if content_hash(path) != expected:
        raise ValueError("Wrong source file")
    data = subprocess.check_output(audio._command(path, RATE, 2, ffmpeg)+["pipe:1"],
                                  timeout=300, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if hashlib.sha256(data).hexdigest() != pcm:
        raise ValueError("Wrong source PCM")
    return np.frombuffer(data, dtype="<f4").reshape(-1, 2)


def _texture_probes():
    for t in (-1639, -991, -412, -7, 7, 412, 991, 1639):
        yield "move", t
    for t in (-9771, -5641, 5641, 9771):
        yield "exchange", t
    for t in (-157, -67, 67, 157):
        yield "move_core", t
    yield from (("mirror", 413), ("mute", 37), ("gain", 0), ("scramble", 576))


def _texture_wave(x, frame, offsets, name, amount):
    if name not in ("gain", "scramble"):
        return _sample(x, frame, offsets, name, amount, RATE)
    data = x[frame+offsets].copy()
    if name == "gain":
        data *= .66
    else:
        rng = np.random.default_rng(frame+11)
        idx = np.flatnonzero(abs(offsets) < amount)
        data[idx] = data[rng.permutation(idx)]
    return data


def _result(counter, failures, locations):
    return dict(counts=dict(counter), failed=failures, positions=locations,
                passed=bool(locations and counter["passed"] == locations
                            and counter["trials"] and not failures))


def check_texture(x, case, *, detector=find_repeats, builtin=False):
    """Measure all 1,223 registered landmarks, including every negative probe."""
    ticks = np.asarray(case["ticks"])
    counts, failed, total = Counter(), [], 0
    operations = list(_trials(RATE) if builtin else _texture_probes())
    radius = round(.100*RATE)
    offsets = np.arange(-radius-1, radius)
    for channel, panel in case["texture"].items():
        refs = np.asarray(panel["refs"])
        models = (_prepare(x, refs, RATE, case["meter"], channel, 5)
                  if len(refs) >= 9*case["meter"] else [])
        events = panel["events"]
        total += len(events)
        batches = defaultdict(list)
        bounds = []
        rejected = set()
        for i, (slot, frame, m, lo, hi, prior) in enumerate(events):
            if (not 0 <= m < len(models) or not 0 <= slot < len(ticks)
                    or not .26*RATE <= frame < len(x)-.26*RATE):
                raise ValueError("Invalid reference or unavailable context")
            bounds.append([lo, hi])
            batches[m].extend((i, k, frame, name, amount)
                              for k, (name, amount) in enumerate(operations))
        for m, items in batches.items():
            for n in range(0, len(items), 32):
                batch = items[n:n+32]
                stereo = np.stack([_texture_wave(x, t, offsets, op, d)
                                   for _, _, t, op, d in batch])
                starts = radius+1+np.arange(len(batch))*len(offsets)
                table = detector(stereo.reshape(-1, 2), starts, RATE, [models[m]])
                for b, (i, k, frame, name, amount) in enumerate(batch):
                    slot, _, _, _, _, prior = events[i]
                    before = dict(prior).get(k, "pass") if not builtin else "pass"
                    expected = amount if name in ("move", "gain") else None
                    observed = table.get(b, [])
                    hit = observed[0] if len(observed) == 1 else {}
                    seen = hit.get("offset")
                    counts["trials"] += 1
                    counts["negative" if expected is None else "positive"] += 1
                    if seen != expected or len(observed) > 1:
                        rejected.add(i)
                        counts["new_failures" if before == "pass" else "remaining"] += 1
                        failed.append([channel, slot, name, amount, expected, seen, len(observed)])
                    else:
                        counts["exact"] += 1
                        counts["exact_sample" if expected is not None else "rejected_decoys"] += 1
                        counts["recovered"] += int(before != "pass")
                        if seen is not None:
                            bounds[i].extend(frame+p-seen for p in hit["bounds"])
        for i, (slot, frame, *_) in enumerate(events):
            lo, hi = min(bounds[i]), max(bounds[i])
            if ((hi-lo)*4000 > RATE or not _assigned(ticks, slot, [lo-ticks[slot], hi-ticks[slot]])):
                rejected.add(i)
                failed.append([channel, slot, "span_or_assignment", int(lo), int(hi)])
        counts["passed"] += len(events)-len(rejected)
    return _result(counts, failed, total)


def check_rises(x, case):
    from superdj.attack_rises import probe_rise
    ticks = np.asarray(case["ticks"])
    counts, failed = Counter(), []
    for slot, frame, lo, hi, prior in case["rises"]:
        outcome = probe_rise(x, ticks, RATE, slot, frame, [lo, hi])
        counts["passed"] += int(outcome["passed"])
        for k, item in enumerate(outcome["probes"]):
            before = k-34 in prior
            counts["trials"] += 1
            counts["positive" if item["positive"] else "negative"] += 1
            if item["passed"]:
                counts["passed_trials"] += 1
                counts["exact_sample" if item["positive"] else "rejected_decoys"] += 1
                counts["recovered"] += int(before)
            else:
                counts["remaining" if before else "new_failures"] += 1
                failed.append([slot, frame, k, item["mode"], item["samples"], item.get("near"),
                               item.get("pinned"), item.get("status")])
    return _result(counts, failed, len(case["rises"]))


def _interval_probes():
    for role in (0, 1):
        for motion in (0, -24, 24, -816, 816, "mute", "reverse",
                       -191, 191, -943, 943, -1211, 1211):
            yield role, motion


def check_intervals(x, case, *, detector=None, evidence=None):
    """Move either recording, measure without telling the detector which one."""
    if detector is None:
        from superdj.attack_intervals import _measure as detector
    ticks = np.asarray(case["ticks"][::4])
    reach = min(round(RATE*.095), (int(min(np.diff(ticks)))-1)//2-round(.110*RATE))
    radius = reach+round(.110*RATE)
    length = 2*radius+1
    links = case["intervals"]
    tasks = [(i, s, d) for i in range(len(links)) for s, d in _interval_probes()]
    counts, failed, rejected = Counter(), [], set()
    local_only = set()
    observed = [list(entry[3]) for entry in links]
    for k in range(0, len(tasks), 12):
        batch = tasks[k:k+12]
        stereo = np.empty((2*len(batch), length, 2), dtype=x.dtype)
        for j, (i, role, motion) in enumerate(batch):
            for side, index in enumerate(links[i][:2]):
                frame = int(ticks[index])
                if role == side and isinstance(motion, int):
                    frame -= motion
                if not radius < frame <= len(x)-radius:
                    raise ValueError("Incomplete interval context")
                stereo[2*j+side] = x[frame-radius-1:frame+radius]
            if motion == "mute":
                stereo[2*j+role].fill(0)
            elif motion == "reverse":
                stereo[2*j+role] = stereo[2*j+role, ::-1].copy()
        centres = radius+1+np.arange(2*len(batch))*length
        pairs = [(2*j, 2*j+1) for j in range(len(batch))]
        results = {q["first"]//2: q for q in detector(
            stereo.reshape(-1, 2), pairs, centres, RATE, reach)}
        for j, (i, role, motion) in enumerate(batch):
            row = results.get(j)
            if evidence is not None:
                # The detector has returned before the probe ID and sign are recorded.
                # Preserve actual samples, including every local-only observation.
                evidence.append([case["key"], i, role, motion, None if row is None else [
                    row["reference"], row["corroboration"], row.get("centred"),
                    bool(row.get("outer_disagreement")), bool(row.get("weak_peak_conflict"))]])
            positive = isinstance(motion, int)
            counts["trials"] += 1
            counts["positive" if positive else "negative"] += 1
            reason = None
            if not positive:
                if row is not None:
                    reason = "false"
            elif row is None:
                reason = "missing"
            else:
                if row.get("outer_disagreement"):
                    counts["limited_to_core"] += 1
                    local_only.add(i)
                delta = motion if role == 1 else -motion
                values = [t-delta for t in row["corroboration"]]
                if not values:
                    raise ValueError("Empty interval evidence")
                observed[i].extend(values)
                if (max(observed[i])-min(observed[i]))*4000 > RATE:
                    reason = "span"
                elif row.get("weak_peak_conflict"):
                    reason = "conflict"
            if reason:
                rejected.add(i)
                counts[reason] += 1
                failed.append([i, *links[i][:3], role, motion, reason])
            else:
                counts["passed_trials"] += 1
    for i, (_, _, family, _) in enumerate(links):
        branch = "additional" if family == "alternate" else "original"
        counts[branch] += 1
        counts[branch+"_passed"] += int(i not in rejected)
        if i not in rejected:
            counts["local_only" if i in local_only else "full_context"] += 1
            counts["identical_sample"] += int(min(observed[i]) == max(observed[i]))
            counts["within_250us"] += int((max(observed[i])-min(observed[i]))*4000 <= RATE)
    counts["passed"] = len(links)-len(rejected)
    return _result(counts, failed, len(links))


def evaluate(cases, paths, ffmpeg, check, *, decode=_decode):
    grouped = defaultdict(list)
    for case in cases:
        grouped[case["sha256"]].append(case)
    counter, failures, locations = Counter(), [], 0
    for sha, batch in grouped.items():
        if sha not in paths:
            raise ValueError(f"Local audio unavailable for {batch[0]['key']}")
        if len(set(v["pcm"] for v in batch)) != 1:
            raise ValueError("Incompatible PCM fingerprints")
        x = decode(Path(paths[sha]), sha, batch[0]["pcm"], ffmpeg)
        for case in batch:
            result = check(x, case)
            locations += result["positions"]
            counter.update(result["counts"])
            failures.extend([[case["key"], *data] for data in result["failed"]])
            print(case["key"], result["positions"], result["counts"].get("trials", 0),
                  len(result["failed"]), "failures", flush=True, file=sys.stderr)
        del x
    return _result(counter, failures, locations)


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--case")
    parser.add_argument("--suite", choices=["texture", "builtin", "intervals", "rises"], default="texture")
    parser.add_argument("--interval-details", action="store_true", help="Include each signed trial and all returned lags")
    args = parser.parse_args(argv)
    if args.interval_details and args.suite != "intervals":
        parser.error("Use --interval-details only for the interval benchmark")
    evidence = [] if args.interval_details else None
    paths = json.loads(args.sources.read_text("utf-8-sig"))
    key = "texture" if args.suite == "builtin" else args.suite
    cases = [v for v in read_cases() if key in v and (not args.case or v["key"] == args.case)]
    if not cases:
        parser.error("No such panel")
    with limit_scope(native=True):
        def check(x, panel):
            if key == "rises":
                return check_rises(x, panel)
            if key == "intervals":
                return check_intervals(x, panel, evidence=evidence)
            return check_texture(x, panel, builtin=args.suite == "builtin")
        report = evaluate(cases, paths, args.ffmpeg, check)
    if evidence is not None:
        report["interval_details"] = evidence
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(run())
