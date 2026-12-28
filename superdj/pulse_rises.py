"""Cross-check a local rise on the original stereo waveform.

There is no isolated percussion track in this diagnostic. The stereo
decompositions observe the same samples. They cannot vote for a drum
classification, or for a different subdivision of the beat.
"""
from itertools import product
from numbers import Integral

import numpy as np

from .pulse_motif import _candidates
from .review_percussion import _check_inputs


def _evidence(z, centre, width, rate):
    ms = rate/1000
    before, after = round(5*ms), round(2*ms)
    selected = []
    for bounds, ratio in _candidates(z, centre, width, ms):
        g = int(bounds[1])
        energy = np.mean(z[g:g+after]**2)
        past = np.mean(z[g-before:g]**2)
        if energy < 1.e-8 or energy < 10**.7 * (past+1.e-12):
            continue
        selected.append((list(map(int, bounds)), float(ratio)))
    return selected


def _rises(audio, position, width, rate):
    # First differences are timestamped by the later sample. Use the same
    # search margin even for a quarter near an incomplete final bar.
    radius = width+round(.025*rate)
    if position <= radius or position+radius > len(audio):
        return None
    start = position-radius
    left, right = np.diff(audio[start-1:position+radius].astype(float), axis=0).T
    together = _evidence(np.hypot(left, right), radius, width, rate)
    if not together:
        return []
    found = []
    for name, a, b in (("LR", left, right), ("MS", (left+right)*.5, (left-right)*.5)):
        l, r = (_evidence(y, radius, width, rate) for y in (a, b))
        for total, first, second in product(together, l, r):
            rows = total, first, second
            lo, hi = min(g[0][0] for g in rows), max(g[0][2] for g in rows)
            if (hi-lo)*1_000_000 <= rate*250:
                found.append(dict(view=name, frame=start+total[0][1],
                                  bounds=[start+lo, start+hi],
                                  estimates=[[start+p for p in times] for times, _ in rows],
                                  contrast=min(v for _, v in rows)))
    return found


def _local_group(hits, rate):
    # Never collapse two contacts via a chain of neighbouring estimates.
    groups = []
    for hit in sorted(hits, key=lambda x: (x["bounds"][0], x["bounds"][1])):
        lo, hi = hit["bounds"]
        if not groups or (hi-groups[-1]["bounds"][0])*1_000_000 > 250*rate:
            groups.append(dict(frame=hit["frame"], bounds=[lo, hi], evidence=[hit]))
        else:
            group = groups[-1]
            group["evidence"].append(hit)
            group["bounds"][1] = max(group["bounds"][1], hi)
            # One vote per total-energy estimate, not per channel pairing.
            points = sorted({q["frame"] for q in group["evidence"]})
            group["frame"] = points[(len(points)-1)//2]
    return groups


def _pin(audio, at, rate):
    """Repeat the estimate in a window referenced to the sound itself."""
    width = round(.009*rate)
    frame = at
    intervals = []
    for _ in range(3):
        sample = _rises(audio, frame, width, rate)
        if not sample:
            return None
        near = [q for q in _local_group(sample, rate)
                if abs(q["frame"]-at)*4000 <= rate]
        if len(near) != 1:
            return None
        best = near[0]
        intervals.extend(best["bounds"])
        if (max(intervals)-min(intervals))*4000 > rate:
            return None
        if frame == best["frame"]:
            return frame, min(intervals), max(intervals)
        frame = best["frame"]
    return None


def _tests(rate, verify):
    ms = rate/1000
    shifts = (0, -1, 1, -round(.5*ms), round(.5*ms), -round(17*ms), round(17*ms))
    tests = [("move", move) for move in shifts]
    core = round(4*ms)
    donor = round(80.25*ms)
    tests.extend([("reverse", 0), ("mute", round(ms)), ("mute", core),
                  ("replace", donor), ("replace", -donor),
                  ("move_centre", round(3*ms)), ("move_centre", -round(3*ms))])
    if verify:
        for delta in (.15, .52, 12, 26.85):
            step = round(delta*ms)
            tests.extend([("move", -step), ("move", step)])
        tests.extend([("invert", 0), ("swap", 0), ("gain", 0), ("silence", 0),
                      ("mute", round(2*ms)), ("mute", round(6*ms))])
        for sign in (-1, 1):
            tests.extend([("move_centre", sign*round(ms)),
                          ("move_centre", sign*round(6*ms)),
                          ("replace", sign*round(240.35*ms))])
    return tests


def _probe(source, centre, width, group, rate, verify=False):
    """Test position under interventions on samples, including border crossings."""
    at = group["frame"]
    ms = rate/1000
    core = round(4*ms)
    tests = _tests(rate, verify)
    span = max(abs(s) for op, s in tests if op == "move")
    offset = max(abs(s) for op, s in tests if op == "replace")
    margin = round((35 if verify else 25)*ms)
    half = width+round((35 if verify else 21)*ms)+margin+1
    if (centre < half+span or centre+half+span > len(source)
            or at+offset+core >= len(source) or at-offset-core < 0):
        return dict(status="incomplete_context", passed=False, checks=[])
    witnesses = list(group["bounds"])
    checks = []
    # The first 14 probes retain their exact original search margins.
    for index, (mode, value) in enumerate(tests):
        reach = width+round((21 if index < 14 else 35)*ms)
        radius = reach+margin+1
        wave = np.arange(centre-radius, centre+radius)
        change = value if mode == "move" else 0
        batch = source[wave-change]
        stationary = mode in ("invert", "swap", "gain")
        if mode == "reverse":
            batch = batch[::-1]
        elif mode == "invert":
            batch = -batch
        elif mode == "swap":
            batch = batch[:, ::-1]
        elif mode == "gain":
            batch = batch*.5
        elif mode == "silence":
            batch[:] = 0
        elif mode != "move":
            selected = np.abs(wave-at) < (value if mode == "mute" else core)
            if mode == "mute":
                batch[selected] = 0
            else:
                donor = value if mode == "replace" else -value
                batch[selected] = source[wave[selected]+donor]
        recovered = _local_group(_rises(batch, radius, reach, rate), rate)
        close = []
        start = centre-radius
        for hit in recovered:
            frame = hit["frame"]+start
            lo, hi = [n+start for n in hit["bounds"]]
            if abs(frame-at-change)*4000 <= rate:
                close.append([frame, lo, hi])
        record = dict(mode=mode, samples=value, observed=close)
        passed = not close
        if mode == "move" or stationary:
            passed = len(close) == 1
            if passed:
                candidate, lo, hi = close[0]
                witnesses.extend([lo-change, hi-change])
                if verify:
                    pinned = _pin(batch, candidate-start, rate)
                    if pinned is not None:
                        record["centred"] = [s+start for s in pinned]
                        witnesses.extend([s+start-change for s in pinned[1:]])
                    passed = pinned is not None and pinned[0]+start == at+change
                passed = passed and (max(witnesses)-min(witnesses))*4000 <= rate
        record["passed"] = bool(passed)
        checks.append(record)
    accepted = all(v["passed"] for v in checks)
    return dict(status="consistent" if accepted else "unstable",
                passed=accepted, checks=checks, bounds=[min(witnesses), max(witnesses)])


def local_rises(source, guides, rate, *, origin=0, challenge=True, verify=False,
                examine=None):
    """Report acoustic changes, keeping alternatives and empty slots apart."""
    if (not isinstance(origin, Integral) or isinstance(origin, bool) or origin < 0
            or type(challenge) is not bool or not isinstance(source, np.ndarray)):
        raise ValueError("Invalid origin or source")
    if type(verify) is not bool or (verify and not challenge):
        raise ValueError("Verification requires active challenges")
    ticks = _check_inputs(source, guides, rate, fast=True)
    rate, origin = int(rate), int(origin)
    # Keep neighbouring guides even for an isolated follow-up check.
    # Otherwise a masked clock would change the width of the search.
    try:
        selected = range(len(ticks)) if examine is None else list(examine)
    except TypeError as exc:
        raise ValueError("Invalid positions") from exc
    if any(not isinstance(i, Integral) or isinstance(i, bool) or not 0 <= i < len(ticks)
           for i in selected):
        raise ValueError("Invalid positions")
    wanted = set(map(int, selected))
    cells, skipped = [], []
    for i in sorted(wanted):
        t = ticks[i]
        half = min(int(p) for p in np.diff(ticks[max(0, i-1):i+2]))*.48
        width = round(min(half, .1*rate))
        rises = _rises(source, int(t), width, rate)
        if rises is None:
            skipped.append(i)
            continue
        if not rises:
            continue
        groups = _local_group(rises, rate)
        for group in groups:
            if challenge:
                proof = _probe(source, int(t), width, group, rate, verify)
                for case in proof["checks"]:
                    case["observed"] = [[x+origin for x in row] for row in case["observed"]]
                    if "centred" in case:
                        case["centred"] = [p+origin for p in case["centred"]]
                if "bounds" in proof:
                    proof["bounds"] = [p+origin for p in proof["bounds"]]
                group["challenge"] = proof
            group["frame"] += origin
            group["bounds"] = [p+origin for p in group["bounds"]]
        for hit in rises:
            hit["frame"] += origin
            hit["bounds"] = [p+origin for p in hit["bounds"]]
            hit["estimates"] = [[p+origin for p in row] for row in hit["estimates"]]
        only = len(groups) == 1
        passed = only and challenge and groups[0]["challenge"]["passed"]
        status = "acoustic_rise" if passed else (
            "competing_rises" if not only else "unverified_rise")
        cells.append(dict(slot=i, guide=int(t)+origin, fronts=groups,
                          status=status,
                          frame=groups[0]["frame"] if passed else None,
                          corroborating_frames=groups[0]["challenge"]["bounds"] if passed else None))
    return dict(cells=cells, advisory_only=True, examined=len(wanted)-len(skipped),
                skipped=skipped, scope="Local changes in level only. Instrument unknown.")
