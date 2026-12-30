"""Audit five independent separation windows per disputed passage.

The reference table contains signed sample offsets. Its two measures are
intentionally different. The historical comparison asks whether each
phase probe lies near the chosen sample. The stricter span includes the
four or five agreeing witnesses and every probe in a single interval.
Retain all disagreements and score review-only cues separately.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
from itertools import accumulate
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from superdj import audio
from superdj.attack_review import compare_crops, inspect_crop
from superdj.attack_witness import compare_layers, inspect_layers
from superdj.history import content_hash
from superdj.pulse_consensus import context_consensus
from superdj.pulse_stability import phase_probe
from superdj.resource_limits import limit_scope, load_settings
from superdj.review_events import analyze_percussion
from superdj.storage_budget import WorkBudget, validate_storage_path, workstation_policy
from tools.compare_pulse_windows import RATE
from tools.replay_pulse_archive import (_digest, _dump, _pcm_digest, _save,
                                        pipeline_hash, shift_checks)
from tools.review_local_separator import isolate_for_review


BANK = "f6d2d426e2bbad8f9ded180f92a9dd01c55d782e6c72278fd66dbaa22f752f0b"


def read_cases():
    data = Path(__file__).with_name("pulse-contexts-v1.json").read_bytes().replace(b"\r\n", b"\n")
    if _digest(data) != BANK:
        raise ValueError("Unexpected context collection")
    return json.loads(data)


def _votes(case, packed):
    """Reconstruct only the timing votes, with no synthesized samples or layer."""
    origins = case["crops"]
    ticks = list(accumulate(case["clock"]))
    if len(origins) != 5 or len(ticks) != len(packed):
        raise ValueError("Missing context or position")
    passes = []
    for k, (start, stop, *_) in enumerate(origins):
        entries = []
        for i, (t, row) in enumerate(zip(ticks, packed)):
            offset = row[3][k]
            meta = None if offset is None else dict(offset=offset, raw_agreement=bool(row[6] & (1 << k)))
            entries.append(dict(slot=i, guide=t-start, event=meta,
                                frame=None if offset is None else t-start+offset))
        passes.append(dict(start=start, stop=stop, rows=entries))
    return passes


def _historical(vote, times):
    """Original comparison against the selected medoid in the reference reports."""
    if vote["votes"] < 4 or any(t is None for t in times):
        return False
    chosen = vote["frame"]-vote["guide"]
    historical = all(abs(chosen-t)*4000 <= RATE for t in times)
    spread = max(times)-min(times)
    if spread*4000 > RATE:
        raise ValueError("Inconsistent phase probes")
    return historical


def score(case, packed):
    passes = _votes(case, packed)
    votes = context_consensus(passes, RATE, beats_per_bar=case["meter"], max_span_us=250)
    checked = []
    for row, vote in zip(packed, votes, strict=True):
        count, chosen, passed, offsets, phase, trials, _ = row
        if (len(offsets) != 5 or len(trials) != 3 or count != vote["votes"] or
                chosen != vote.get("offset_samples") or trials[0] != offsets[0]):
            raise ValueError("Inconsistent observations")
        valid, width, jointly = False, None, False
        if phase == "stable":
            if None in trials:
                raise ValueError("Incomplete phase probes")
            valid = _historical(vote, trials)
            if count >= 4:
                evidence = [offsets[k] for k, crop in enumerate(case["crops"])
                            if crop[0] in vote["starts"]]
                if count != len(evidence) or None in evidence:
                    raise ValueError("Missing selected votes")
                width = max(evidence+trials)-min(evidence+trials)
                jointly = width*4000 <= RATE
        if bool(passed) != valid:
            raise ValueError("Mismatched historical decision")
        checked.append((chosen, count, valid, jointly, width))
    return checked


def compare(before, after):
    counters = [Counter() for _ in range(4)]
    for i, (left, right) in enumerate(zip(before, after, strict=True)):
        c = counters[i % 4]
        c["positions"] += 1
        for label, obs in (("old", left), ("new", right)):
            c[label+"_four"] += obs[1] >= 4
            c[label+"_phase"] += obs[2]
            c[label+"_joint"] += obs[3]
        if left[2] and right[2]:
            shift = abs(left[0]-right[0])
            c["moved"] += shift*4000 > RATE
            c["over_3ms"] += shift*1000 > 3*RATE
            c["same_sample"] += shift == 0
        c["lost"] += left[2] and not right[2]
        c["gained"] += right[2] and not left[2]
    return counters


def _combine(case, results):
    meter = case["meter"]
    passes = [a["pass"] for a in results]
    probe = results[0]["phase"]
    if probe["status"] != "measured":
        raise ValueError("Baseline phase check unavailable")
    strict = context_consensus(passes, RATE, beats_per_bar=meter, max_span_us=250)
    packed = []
    for i, (vote, obs) in enumerate(zip(strict, probe["cells"], strict=True)):
        tick = vote["guide"]
        times, raw = [], 0
        for k, part in enumerate(passes):
            row = part["rows"][i]
            measured = row.get("frame") is not None and not row.get("clipped")
            times.append(row["frame"]+part["start"]-tick if measured else None)
            if (row.get("event") or {}).get("raw_agreement"):
                raw |= 1 << k
        trials = [None if obs[key] is None else obs[key]+passes[0]["start"]-tick
                  for key in ("original", "earlier", "later")]
        ok = obs["status"] == "stable" and _historical(vote, trials)
        packed.append([vote["votes"], vote.get("offset_samples"), int(ok), times,
                       obs["status"], trials, raw])
    score(case, packed)
    review = compare_crops([p["review"] for p in results], strict, RATE, beats_per_bar=meter)
    cues = [[c["slot"], c["status"], None if c["audition_frame"] is None
             else c["audition_frame"]-c["guide"]] for c in review["cells"] if c["proposals"]]
    local = compare_layers([p["layers"] for p in results], strict, RATE)
    layers = []
    for row in local["measurements"]:
        t = row["guide"]
        layers.append([row["slot"], row["method"], row["status"], row["span_samples"],
                       None if row["frame"] is None else row["frame"]-t,
                       None if row["noise_onset"] is None else row["noise_onset"]-t,
                       row["votes"], row["noise_votes"]])
    return dict(observed=packed, cues=cues, review_only=review["counts"],
                layers=layers, layer_counts=local["counts"],
                controls=Counter({k: sum(len(p["controls"][k]) for p in results)
                                  for k in ("tested", "alarms", "unscored")}))


def _run_crop(case, n, pcm, devices):
    start, stop, stereo_sha, drum_sha = case["crops"][n]
    source = pcm[start:stop]
    if len(source) != stop-start or _pcm_digest(source) != stereo_sha:
        raise ValueError(f"Different source samples for {case['key']} crop {n}")
    drums = isolate_for_review(source, devices)
    if _pcm_digest(drums) != drum_sha:
        raise ValueError(f"Different drum samples for {case['key']} crop {n}")
    ticks = np.cumsum(case["clock"], dtype=np.int64)-start
    meter = case["meter"]
    rows = analyze_percussion(source, drums, ticks, RATE, beats_per_bar=meter)
    probe = phase_probe(source, drums, ticks, RATE, rows, beats_per_bar=meter) if n == 0 else None
    local = inspect_crop(source, drums, ticks, rows, RATE, origin=start, beats_per_bar=meter)
    layers = inspect_layers(source, drums, ticks, rows, RATE, origin=start)
    controls = shift_checks(source, drums, rows)
    if _pcm_digest(source) != stereo_sha or _pcm_digest(drums) != drum_sha:
        raise ValueError("Detector edited input")
    return {"pass": dict(start=start, stop=stop, rows=rows), "phase": probe,
            "controls": controls, "review": local, "layers": layers}


def fingerprint():
    root = Path(__file__).resolve().parents[1]
    files = [Path(__file__), *sorted((root/"superdj").glob("attack*.py"))]
    return _digest(_dump([BANK, pipeline_hash(),
                          [_digest(p.read_bytes().replace(b"\r\n", b"\n")) for p in files]]))


def _read(path, ident):
    packet = json.loads(gzip.decompress(path.read_bytes()))
    if packet["key"] != ident or packet["digest"] != _digest(_dump([ident, packet["measurements"]])):
        raise ValueError("Stale context evidence")
    return packet["measurements"]


def _live(case, folder, signature, policy, paths):
    results = []
    pcm = None
    for i in range(len(case["crops"])):
        ident = _digest(_dump([signature, case["key"], i]))
        path = folder / f"{case['key']}-{i}.json.gz"
        validate_storage_path(path)
        if path.resolve() != path:
            raise ValueError("Invalid local checkpoint path")
        if not path.is_file():
            if paths is None:
                raise ValueError("Missing context measurements")
            if pcm is None:
                sha = case["sha256"]
                filename = Path(paths[sha])
                if not filename.is_absolute() or content_hash(filename) != sha:
                    raise ValueError("Wrong audio recording for "+case["key"])
                cmd = audio._command(filename, RATE, 2, policy["ffmpeg"])+["pipe:1"]
                pcm = np.frombuffer(subprocess.check_output(
                    cmd, timeout=180, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)),
                    dtype="<f4").reshape(-1, 2)
            result = _run_crop(case, i, pcm, policy["gpu_devices"])
            _save(path, dict(key=ident, measurements=result, digest=_digest(_dump([ident, result]))))
            del result
        results.append(_read(path, ident))
    return _combine(case, results)


def summary(cases, fresh=None):
    counters = [Counter() for _ in range(4)]
    controls, cues, layer_types, groups = Counter(), Counter(), Counter(), {}
    if fresh is not None and set(fresh) != {case["key"] for case in cases}:
        raise ValueError("Missing or repeated passages")
    for case in cases:
        key = case["key"]
        if fresh is None:
            left, right = case["r7"], case["r16"]
        else:
            report = fresh[key]
            left, right = case["r16"], report["observed"]
            cues.update(report["review_only"])
            layer_types.update(report["layer_counts"])
            controls.update(report["controls"])
        values = compare(score(case, left), score(case, right))
        groups[key] = sum(values, Counter())
        for bucket, more in zip(counters, values):
            bucket.update(more)
    return dict(by_subdivision=counters, total=sum(counters, Counter()), passages=groups,
                controls=controls, review_only=cues, layer_counts=layer_types)


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, help="Local hash-to-filename map for live separation")
    parser.add_argument("--output", type=Path, help="Directory for measured windows")
    parser.add_argument("--save", type=Path, help="New comparison file in private working folder")
    args = parser.parse_args(argv)
    cases = read_cases()
    if args.output is None:
        if args.save or args.sources:
            parser.error("Use --output for live analysis or a saved replay")
        print(_dump(summary(cases)).decode())
        return 0
    policy = workstation_policy()
    if not policy.get("storage_root") or not load_settings().enabled:
        parser.error("Configure a local working folder and resource limits first")
    out = args.output.absolute()
    validate_storage_path(out)
    if out.resolve() != out:
        parser.error("Specify a direct local folder")
    budget = WorkBudget(int(policy["storage_max_gb"]*10**9), [Path(policy["storage_root"])])
    paths = None
    if args.sources:
        if not policy.get("gpu_devices"):
            parser.error("Use the configured separation environment")
        paths = json.loads(args.sources.read_text("utf-8-sig"))
        budget.check(1000000000)
        out.mkdir(exist_ok=True)
    results = {}
    signature = fingerprint()
    began = time.monotonic()
    with limit_scope(native=True):
        for i, case in enumerate(cases, 1):
            if paths is not None:
                budget.check(50000000)
            key = case["key"]
            results[key] = _live(case, out, signature, policy, paths)
            print(i, key, round(time.monotonic()-began, 1), flush=True)
    report = summary(cases, results)
    if args.save:
        file = args.save.absolute()
        validate_storage_path(file)
        if file.resolve() != file or file.exists():
            parser.error("Choose a new comparison file under the working root")
        data = _dump(dict(bank=BANK, pipeline=signature, measurements=results, summary=report))
        with file.open("xb") as stream:
            stream.write(data)
        if file.read_bytes() != data:
            raise OSError("Unverified context report")
    print(_dump(report).decode())
    return int(bool(report["controls"].get("alarms") or report["total"].get("lost")
                    or report["total"].get("moved")))


if __name__ == "__main__":
    raise SystemExit(run())
