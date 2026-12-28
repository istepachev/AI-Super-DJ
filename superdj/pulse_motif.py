"""Identify recurring abrupt changes in a source without quantizing them.

Localize each occurrence first. Fit times on three window sizes
per occurrence, then align physical waveforms from different bars, without sharing
an onset estimate. Only the local observations may supply the reported
frame. This check is additional evidence, not a classification as drums.
"""
from numbers import Integral

import numpy as np
from scipy.signal import find_peaks
from scipy.ndimage import maximum_filter1d

from .review_families import _mapmany
from .review_percussion import _check_inputs


def _break(power, centre, scale, before, after):
    """Two-variance change point. The second segment must rise."""
    lo, hi = centre - round(before * scale), centre + round(after * scale)
    split = np.arange(lo + round(.5 * before * scale),
                      hi - round(.6 * after * scale))
    n, m = split - lo, hi - split
    left = (power[split] - power[lo]) / n
    right = (power[hi] - power[split]) / m
    score = n * np.log(left + 1.e-12) + m * np.log(right + 1.e-12)
    j = np.argmin(np.where(right > left, score, np.inf))
    return int(split[j]), float((right[j] + 1.e-12) / (left[j] + 1.e-12))


def _locate(power, centre, ms):
    centre, _ = _break(power, centre, ms, 5, 2)
    trials = [_break(power, centre, ms, u, v)
              for u, v in ((5, 2), (4, 1.5), (2, 1.5))]
    frames = sorted(t for t, _ in trials)
    contrast = min(g for _, g in trials)
    if frames[-1] - frames[0] <= .25 * ms and contrast >= 4:
        return frames, contrast


def _candidates(data, centre, width, ms):
    """Find changes independently of every other occurrence."""
    pre, post = round(5 * ms), round(2 * ms)
    power = np.r_[0., np.cumsum(data * data)]
    sites = np.arange(centre - width, centre + width + 1)
    past = (power[sites] - power[sites - pre]) / pre
    future = (power[sites + post] - power[sites]) / post
    top = float(np.max(future))
    if top < 1.e-8:
        return []
    # A louder neighbour at the edge of the search must not set the
    # floor of an unrelated rise near the centre of the subdivision.
    peak = maximum_filter1d(future, 2 * round(5 * ms) + 1)
    def starts(level, maximum):
        contrast = future / (past + np.maximum(.0003 * level, 1.e-13))
        score = contrast ** .61 * future ** .39
        peaks = find_peaks(score, distance=round(ms))[0]
        peaks = peaks[(future[peaks] >= np.maximum(1.e-8, .003 * level[peaks]))
                      & (future[peaks] >= 5 * past[peaks])]
        return peaks[np.argsort(-score[peaks], kind="stable")[:maximum]]
    # Also test the onset of a wider accent, not just its loudest part.
    seeds = dict.fromkeys([*starts(peak, 12), *starts(np.full_like(peak, top), 5)])
    seen = set()
    result = []
    for i in seeds:
        check = _locate(power, sites[i], ms)
        if not check:
            continue
        times, gain = check
        if times[1] in seen or abs(times[1] - centre) > width:
            continue
        seen.add(times[1])
        result.append((times, gain))
    return result


def _patch(audio, frame, half, side):
    tape = audio[frame - half - 1:frame + half].astype(np.float64)
    return np.diff((tape[:, 0] + (-1 if side else 1) * tape[:, 1]) * .5)


def _votes(data, pivot, peers, rate):
    """Search at full rate on both sides of each independent estimate."""
    ms = rate / 1000
    reach = round(8 * ms)
    for begin in range(0, len(peers), 32):
        group = peers[begin:begin + 32]
        tests = []
        for before, after in ((5, 20), (1.5, 6), (.6, 2.1)):
            a, b = round(ms * before), round(ms * after)
            ref = data[pivot - a:pivot + b]
            bank = np.stack([y[f[1] - a - reach:f[1] + b + reach]
                             for _, y, f in group])
            tests.append(_mapmany(bank[:, :, None], ref[:, None], reach, rate))
        all_tests = np.stack(tests, axis=1)
        for (slot, _, times), triple in zip(group, all_tests):
            lags = triple[:, 0].astype(int)
            if (np.max(np.abs(lags)) > .25 * ms or np.ptp(lags) > .25 * ms
                    or np.min(triple[:, 1]) < .58 or np.min(triple[:, 2]) < .07
                    or np.min(triple[:, 3]) < 5):
                continue
            yield slot, times, triple


def _check(tapes, candidate, peers, ticks, rate, bar, origin, side):
    i, times, strength = candidate
    ms, pivot = rate / 1000, times[1]
    matches = {}
    subject = tapes[i]
    offset = int(ticks[i] + origin) - len(subject) // 2
    disputed = []
    for j, stamps, triple in _votes(subject, pivot, peers, rate):
        # A peak at the margin may conceal an incompatible onset range.
        # Test all nine projections before selecting the peer for a bar.
        earliest = pivot + stamps[0] - stamps[1] - int(max(triple[:, 0]))
        latest = pivot + stamps[2] - stamps[1] - int(min(triple[:, 0]))
        gap = max(times[2], latest) - min(times[0], earliest)
        if gap * 1_000_000 > 250 * rate:
            disputed.append(dict(slot=j, span_samples=gap,
                                 projected_frames=[offset + earliest, offset + latest]))
            continue
        prev = matches.get(j // bar)
        if prev is None or min(triple[:, 1]) > min(prev[2][:, 1]):
            matches[j // bar] = j, stamps, triple
    if len(matches) < 3:
        return
    position = pivot + offset
    evidence = []
    observations = [t + offset for t in times]
    stack = []
    span = round(12 * ms)
    for j, frames, tests in matches.values():
        lag = int(np.median(tests[:, 0]))
        anchor = frames[1] + lag
        patch = tapes[j][anchor - span:anchor + span]
        stack.append(patch / max(1.e-9, np.linalg.norm(patch)))
        # Every lag and every independent localisation must agree.
        observations.extend(position + t - frames[1] - int(d)
                            for t in frames for d in tests[:, 0])
        base = int(ticks[j] + origin) - len(tapes[j]) // 2
        evidence.append(dict(slot=j, frames=[t + base for t in frames],
                             lags=tests[:, 0].astype(int).tolist(),
                             weakest_correlation=float(min(tests[:, 1])),
                             minimum_gap=float(min(tests[:, 2]))))
    # Neither template includes samples from the subject bar.
    templates = []
    for aggregate in (np.mean, np.median):
        shape = aggregate(stack, axis=0)
        check = _locate(np.r_[0., np.cumsum(shape ** 2)], span, ms)
        if not check or check[1] < 10:
            return
        trial = [position + t - span for t in check[0]]
        observations.extend(trial)
        templates.append(trial)
    spread = max(observations) - min(observations)
    if spread * 1_000_000 > 250 * rate:
        return
    return dict(slot=i, bar=i // bar + 1, beat=(i % bar) // 4 + 1,
                subdivision=i % 4, component="side" if side else "mid",
                frame=position, guide=origin + int(ticks[i]),
                gain_db=float(10 * np.log10(strength)),
                trials=[offset + v for v in times], template_trials=templates,
                corroborating_frames=[min(observations), max(observations)],
                spread_samples=spread, peers=evidence, disputed_peers=disputed)


def _positions(audio, ticks, rate, bar, focus, origin, side, borders):
    ms = rate / 1000
    for phase in range(4):
        # Limit the cohort to 16 bars either side of the measured beat.
        # Slide by half a cohort so audio from a long set stays bounded.
        for start in range(0, len(ticks), 8 * bar):
            chosen = [k for k in range(start + phase, min(len(ticks), start + 8 * bar), 4)
                      if k in focus]
            if not chosen:
                continue
            tapes = {}
            bank = []
            nearby = []
            outer = {}
            for j in range(max(phase, min(chosen) - 16 * bar),
                           min(len(ticks), max(chosen) + 16 * bar + 1), 4):
                t = int(ticks[j])
                step = min(np.diff(ticks[max(0, j-1):j+2]))
                # Scale with the subdivision on slow recordings as well.
                # Reserve the complete post-attack template and lag search.
                width = int(min(round(.45 * step), round(100 * ms)))
                half = max(round(80 * ms), width + round(30 * ms))
                if t <= half or t + half > len(audio):
                    continue
                tape = _patch(audio, t, half, side)
                hits = _candidates(tape, half, width, ms)
                if hits:
                    tapes[j] = tape
                    bank.extend((j, f, g) for f, g in hits)
                if borders and j in focus:
                    # Probe the guard region on both sides independently.
                    # Neither the templates nor the ordinary scan see this
                    # extra audio. In particular, two borderline detections
                    # cannot corroborate each other as on-grid repeats.
                    limit = min(round(.6 * step), round(135 * ms))
                    extent = max(half, limit + round(30 * ms))
                    if t <= extent or t + extent > len(audio):
                        continue
                    extended = _patch(audio, t, extent, side)
                    for f, g in _candidates(extended, extent, limit, ms):
                        if abs(f[1] - extent) > width:
                            outer[j] = extended
                            nearby.append((j, f, g))
            for r, (i, stamps, gain) in enumerate(bank + nearby):
                if i not in chosen or gain < 10:
                    continue
                peers = [(j, tapes[j], f) for j, f, _ in bank
                         if j // bar != i // bar and abs(j - i) <= 16 * bar]
                if len({j // bar for j, _, _ in peers}) < 3:
                    continue
                edge = r >= len(bank)
                lookup = {**tapes, i: outer[i]} if edge else tapes
                result = _check(lookup, (i, stamps, gain), peers, ticks, rate,
                                bar, origin, side)
                if result:
                    yield edge, result


def _fronts(details, rate):
    """Report each distinct family, while keeping competing times unresolved.

    Never pool by chaining nearly equal neighbours. The full span across
    every trial in a cluster must fit in the precision budget.
    """
    clusters = []
    for index in sorted(range(len(details)),
                        key=lambda i: details[i]["corroborating_frames"]):
        lo, hi = details[index]["corroborating_frames"]
        if not clusters or (hi - clusters[-1][0]) * 1_000_000 > 250 * rate:
            clusters.append([lo, hi, [index]])
        else:
            clusters[-1][1] = max(clusters[-1][1], hi)
            clusters[-1][2].append(index)
    fronts = []
    for lo, hi, group in clusters:
        chosen = max(group, key=lambda i: (len(details[i]["peers"]), details[i]["gain_db"]))
        fronts.append(dict(frame=details[chosen]["frame"], corroborating_frames=[lo, hi],
                           evidence_indices=group))
    return fronts


def _border_report(boundaries, ticks, rate, origin):
    """Report coordinates without assigning an onset to two adjacent beats."""
    result = []
    for slot, details in sorted(boundaries.items()):
        for event in _fronts(details, rate):
            frame = event["frame"]
            other = slot + (1 if frame > int(ticks[slot]) + origin else -1)
            if not 0 <= other < len(ticks):
                continue
            left, right = sorted((slot, other))
            split = int(ticks[left]) + int(ticks[right]) + 2 * origin
            lo, hi = event["corroborating_frames"]
            nearest = left if 2 * hi < split else right if 2 * lo > split else None
            result.append(dict(template_slot=slot, nearest_slot=nearest,
                               bracket_slots=[left, right], frame=frame,
                               corroborating_frames=[lo, hi],
                               evidence=[details[i] for i in event["evidence_indices"]],
                               status="border_review", advisory_only=True))
    return result


def repeated_changes(source, guides, rate, *, beats_per_bar, origin=0, examine=None,
                     inspect_borders=False):
    """Time abrupt, recurring changes. Keep absent strokes unmeasured.

    Supply the recorded sixteenth positions, without the terminal boundary.
    Optional examine indices select subjects only. Peers always come from
    the same source, same subdivision and at least three other bars.
    Optional border evidence is never assigned to the primary grid.
    """
    if type(inspect_borders) is not bool:
        raise ValueError("inspect_borders must be boolean")
    if (not isinstance(origin, Integral) or isinstance(origin, bool) or origin < 0
            or not isinstance(beats_per_bar, Integral) or beats_per_bar not in (3, 4)
            or isinstance(rate, bool)):
        raise ValueError("Invalid clock origin, rate or meter")
    ticks = _check_inputs(source, guides, rate, fast=True)
    try:
        wanted = range(len(ticks)) if examine is None else list(examine)
    except TypeError as exc:
        raise ValueError("Invalid positions") from exc
    if any(not isinstance(i, Integral) or isinstance(i, bool) or not 0 <= i < len(ticks)
           for i in wanted):
        raise ValueError("Invalid position")
    focus = set(map(int, wanted))
    rate = int(rate)
    groups = {}
    boundaries = {}
    for side in (False, True):
        for edge, result in _positions(source, ticks, int(rate), 4 * int(beats_per_bar),
                                 focus, int(origin), side, inspect_borders):
            target = boundaries if edge else groups
            target.setdefault(result["slot"], []).append(result)
    cells = []
    for slot, details in sorted(groups.items()):
        fronts = _fronts(details, rate)
        certain = len(fronts) == 1
        cells.append(dict(slot=slot, frame=fronts[0]["frame"] if certain else None,
                          guide=details[0]["guide"], evidence=details, fronts=fronts,
                          status="repeated_change" if certain else "competing_changes",
                          corroborating_frames=fronts[0]['corroborating_frames'] if certain else None))
    report = dict(status="measured", cells=cells, examined=len(focus), advisory_only=True,
                  scope="Recurring changes in stereo only. No classification or clock edits.")
    if inspect_borders:
        report["borders"] = _border_report(boundaries, ticks, rate, int(origin))
    return report
