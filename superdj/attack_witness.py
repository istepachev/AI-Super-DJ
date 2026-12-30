"""Audit an instrument that loses the vote to another onset in the same cell.

Repeat the existing ramp and short-rise measurements independently of
which instrument won the cell. The earlier confirmed peers for an echo
are always taken from the unmodified analysis. All source times remain
available. Neither a missing clock vote nor a successful local recheck
can promote this diagnostic to a primary beat.
"""
from __future__ import annotations

from collections import Counter
from numbers import Integral

import numpy as np

from .attack_refinement import _support
from .attack_secondary import _noise_view
from .pulse_ramp import _ramp
from .review_percussion import _check_inputs
from .review_residual import recover_short_rises


def _protected(row):
    return any(v.get(k) for v in (row, row.get("event") or {})
               for k in ("locked", "manual", "close_pair", "clipped", "bass_body",
                         "chirp_fit", "tone_fit"))


def _rising(x, y, centres, reach, rate):
    margin = round(rate*.060)
    data = {}
    for i, guide in centres:
        lo, hi = guide-reach[i], guide+reach[i]
        if lo < margin or hi+margin > len(x):
            continue
        r = _ramp(x, y, lo, hi, rate)
        if r is not None:
            t, spread, corr, raw = r
            data[i] = dict(method="verified_ramp", frame=int(t),
                           trials=[int(t)]+[int(u) for u in raw],
                           spread=int(spread), stereo_correlation=float(corr))
    return data


def _brief(x, y, g, rows, selected, rate):
    """Use the production measurement including its two preceding echoes.

    The short-rise detector considers only eight earlier source cells.
    Split queries nine ways to guarantee that none of the reference events
    is masked, promoted or supplied by another query.
    """
    base = []
    for i, row in enumerate(rows):
        frame = row.get("frame")
        usable = frame is not None and row.get("event") and not _protected(row)
        base.append(dict(slot=i, guide=int(g[i]), locked=True,
                         event=row["event"] if usable else None,
                         reason=row["reason"], frame=frame if usable else None))
    found = {}
    for k in range(9):
        query = [i for i in selected if i % 9 == k]
        if not query:
            continue
        test = list(base)
        for i in query:
            test[i] = dict(slot=i, guide=int(g[i]), event=None, reason="unmeasured")
        runs = recover_short_rises(x, y, test, rate, fast=True)
        for i in query:
            if runs[i].get("event"):
                t = int(runs[i]["frame"])
                event = runs[i]["event"]
                found[i] = dict(method=runs[i]["reason"], frame=t, trials=[t], proof=event)
    return found


def _measurements(x, y, g, rows, indices, widths, rate, shifts):
    reach = [min(round(.073*rate), (w-1)//2) for w in widths]
    for key in ("ramp", "short"):
        remaining = list(indices)
        hits = {}
        for step in shifts:
            if not remaining:
                break
            if key == "ramp":
                found = _rising(x, y, ((i, int(g[i])+step) for i in remaining), reach, rate)
            else:
                found = _brief(x, y, g+step, rows, remaining, rate)
            for i, row in found.items():
                hits.setdefault(i, []).append(dict(row, shift=step))
            remaining = list(found)
        for i, runs in hits.items():
            yield i, runs


def _spectrum(signal, t, rate):
    """Distinguish a broadband hit from an emerging pitched instrument."""
    width = round(.006*rate)
    if t < 0 or t+width > len(signal):
        return
    window = signal[t:t+width].astype(float)*np.hanning(width)[:, None]
    power = np.sum(abs(np.fft.rfft(window, axis=0))**2, axis=1)
    freq = np.fft.rfftfreq(width, 1/rate)
    ring = power[(freq > 1600) & (freq < min(16000, .41*rate))]
    flat = float(np.exp(np.mean(np.log(1.e-20+ring)))/max(1.e-20, np.mean(ring)))
    share = float(ring.sum()/max(1.e-20, power.sum()))
    if min(flat, share) >= .16:
        return dict(flatness=flat, share=share)


def _noise_front(x, y, t, rate):
    """Estimate the start of the increase, separately from the level crossing."""
    step = round(rate*.0005)
    views = []
    for channel, signal in (("source", x), ("layer", y)):
        spectrum = _spectrum(signal, t, rate)
        if not spectrum:
            return
        for shift in (0, -step, step):
            v = _noise_view(signal, t+shift, rate, 0)
            if not v or v["sigma_samples"]*1_000_000 > 90*rate:
                return
            views.append(dict(v, channel=channel, shift=shift, spectrum=spectrum))
    trials = sorted(v["frame"] for v in views)
    if (trials[-1]-trials[0])*8000 > rate or abs(trials[2]-t) > rate*.00096:
        return
    return dict(views=views, trials=trials, frame=trials[2])


def _find_front(record, x, y, runs, g, i, rate, width, shifts):
    times = sorted({view["frame"] for view in runs})
    proofs = [_noise_front(x, y, t, rate) for t in times]
    if not all(proofs):
        return
    trials = sorted(t for view in proofs for t in view["trials"])
    spread = trials[-1]-trials[0]
    if (spread*8000 > rate or any(2*(abs(t-int(g[i]))+max(shifts)) >= width for t in trials)):
        return
    sample = trials[(len(trials)-1)//2]
    proof = _support(x, y, sample, rate)
    if proof:
        record["noise_onset"] = dict(frame=sample, spread=spread, layer=proof, trials=trials,
                                      measurements=proofs, at=times)


def _proof(x, y, g, i, width, rate, shifts, runs):
    method = runs[0]["method"]
    trials = [t for run in runs for t in run["trials"]]
    record = dict(slot=i, method=method, guide=int(g[i]), views=runs,
                  trials=trials, span_samples=max(trials)-min(trials))
    if (len(runs) != len(shifts) or any(r["method"] != method for r in runs)):
        return dict(record, status="incomplete_search")
    if record["span_samples"]*4000 > rate:
        return dict(record, status="different_fronts")
    if any(2*(abs(t-int(g[i]))+max(shifts)) >= width for t in trials):
        return dict(record, status="outside_common_interval")
    evidence = {}
    for t in sorted({run["frame"] for run in runs}):
        receipt = _support(x, y, t, rate)
        if not receipt:
            return dict(record, status="no_independent_layer")
        evidence[str(t)] = receipt
    _find_front(record, x, y, runs, g, i, rate, width, shifts)
    return dict(record, status="measured", frame=runs[0]["frame"], layer=evidence)


def inspect_layers(source, drums, guides, rows, rate, *, origin=0, examine=None):
    """Recheck two physical mechanisms in each selected original cell.

    All returned frames are relative to the supplied crop. Boundaries,
    insufficient evidence and dissent remain explicit. No synthetic times.
    """
    g = _check_inputs(source, guides, rate, fast=True)
    _check_inputs(drums, g, rate, fast=True)
    if (len(rows) != len(g) or not isinstance(origin, Integral) or
            isinstance(origin, bool) or origin < 0 or drums.shape != source.shape or
            np.shares_memory(drums, source) or np.array_equal(drums, source)):
        raise ValueError("Provide a distinct, aligned drum layer and complete cell evidence")
    rate = int(rate)
    widths = [min(int(z) for z in np.diff(g[max(i-1, 0):i+2])) for i in range(len(g))]
    for i, (row, t) in enumerate(zip(rows, g)):
        u = row.get("frame")
        if (row["slot"] != i or row.get("guide") != t or
                isinstance(row["slot"], bool) or u is not None and
                (not isinstance(u, Integral) or isinstance(u, bool) or
                 not 0 <= u < len(source) or 2*abs(int(u)-int(t)) >= widths[i])):
            raise ValueError("Mismatch between source and observations")
    examine = range(len(g)) if examine is None else list(examine)
    if any(not isinstance(i, Integral) or isinstance(i, bool) or not 0 <= i < len(g)
           for i in examine):
        raise ValueError("Invalid requested slot")
    selected = sorted(set(map(int, examine)))
    protected = [i for i in selected if _protected(rows[i])]
    delta = round(.010375*rate)
    shifts = (0, -delta, delta)
    report = dict(rate=rate, start=int(origin), stop=int(origin)+len(source),
                  slots=selected, protected=protected, shifts=list(shifts),
                  advisory_only=True, cells=[])
    if g[0] < delta or g[-1]+delta >= len(source):
        return dict(report, status="insufficient_margin")
    admitted = []
    skipped = set(protected)
    for i in selected:
        if i in skipped:
            continue
        r = widths[i]//2+round(.010*rate)
        wave = drums[max(0, g[i]-r):g[i]+r]
        if np.max(np.abs(wave)) >= .003:
            admitted.append(i)
    for i, runs in _measurements(source, drums, g, rows, admitted, widths, rate, shifts):
        report["cells"].append(_proof(source, drums, g, i, widths[i], rate, shifts, runs))
    return dict(report, status="measured", examined=admitted)


def _numbers(values):
    if any(not isinstance(v, Integral) or isinstance(v, bool) for v in values):
        raise ValueError("Non-integer observation")
    return [int(v) for v in values]


def _check(event, rate, shifts, width, guide, start, stop):
    views = event["views"]
    method = event["method"]
    trials = _numbers([t for v in views for t in v["trials"]])
    if (method not in ("verified_ramp", "short_repeat", "bright_attack") or
            _numbers([v["shift"] for v in views]) != shifts or
            event["trials"] != trials or event["frame"] != trials[0] or
            event["span_samples"] != max(trials)-min(trials) or
            event["span_samples"]*4000 > rate or
            any(t < 0 or t+start >= stop or 2*(abs(t+start-guide)+max(shifts)) >= width
                for t in trials)):
        raise ValueError("Incompatible event measurements")
    expected = [round(rate*dt) for dt in (-.017, .017, -.0005, .0005)]
    for v in views:
        if v["method"] != method or v["trials"][0] != v["frame"]:
            raise ValueError("Changed method or clock")
        if method == "verified_ramp":
            times = v["trials"][1:]
            if len(times) != 4 or max(times)-min(times) != v["spread"]:
                raise ValueError("Missing ramp crossings")
        else:
            evidence = v["proof"]
            if (len(v["trials"]) != 1 or len(evidence["matches"]) < 2 or
                    v["frame"] != event["guide"]+v["shift"]+evidence["offset"] or
                    method == "short_repeat" and
                    len({p["peer"] for p in evidence["proof"]
                         if event["slot"]-8 <= p["peer"] < event["slot"]}) < 2):
                raise ValueError("Missing short-rise support")
        proof = event["layer"][str(v["frame"])]
        if (len(proof["matches"]) != 2 or proof["rejected_shifts"] != expected
                or not abs(proof["broadband_delay"]["lag"])*8000 <= rate):
            raise ValueError("Missing independent layer check")
    return [start+t for t in trials]


def _confirm_noise(event, rate, width, guide, start, stop):
    front = event["noise_onset"]
    check = front["layer"]
    expected = [round(rate*dt) for dt in (-.017, .017, -.0005, .0005)]
    if (len(check["matches"]) != 2 or check["rejected_shifts"] != expected or
            not abs(check["broadband_delay"]["lag"])*8000 <= rate or
            front["at"] != sorted({v["frame"] for v in event["views"]})):
        raise ValueError("Invalid onset evidence")
    step = round(.0005*rate)
    trials = []
    combinations = [(channel, d) for channel in ("source", "layer") for d in (0, -step, step)]
    for t, record in zip(front["at"], front["measurements"], strict=True):
        views = record["views"]
        group = sorted(_numbers([v["frame"] for v in views]))
        if ([(v["channel"], v["shift"]) for v in views] != combinations or
                group != record["trials"] or group[2] != record["frame"] or
                abs(group[2]-t) > rate*.00096):
            raise ValueError("Incomplete noise comparisons")
        for v in views:
            if (not 0 <= v["sigma_samples"]*1_000_000 <= 90*rate
                    or not v["spectrum"]["flatness"] >= .16
                    or not v["spectrum"]["share"] >= .16):
                raise ValueError("Unsupported noise onset")
        trials.extend(group)
    trials.sort()
    if (not trials or trials != front["trials"] or front["spread"] != trials[-1]-trials[0]
            or front["spread"]*8000 > rate or trials[(len(trials)-1)//2] != front["frame"]
            or any(t < 0 or t+start >= stop or
                   2*(abs(t+start-guide)+round(.010375*rate)) >= width for t in trials)):
        raise ValueError("Incorrect onset timing")
    return [t+start for t in trials]


def compare_layers(reports, points, rate):
    """Report signed independent observations. A disagreement remains visible."""
    n = len(points)
    starts = _numbers([v["start"] for v in reports])
    q = _numbers([row["guide"] for row in points])
    rate, = _numbers([rate])
    if (not reports or not n or n % 4 or len(set(starts)) != len(starts)
            or not 16000 <= rate <= 192000 or
            any((b-a)*100 < 6*rate for a, b in zip(q, q[1:]))
            or _numbers([row["slot"] for row in points]) != list(range(n))):
        raise ValueError("Insufficient independent clocks")
    group, noise = {}, {}
    muted = set()
    delta = round(.010375*rate)
    shifts = [0, -delta, delta]
    selected = set(reports[0]["slots"])
    if any(not 0 <= t < n for t in _numbers(selected)):
        raise ValueError("Slot outside source clock")
    for j, report in enumerate(reports):
        start, stop = _numbers([report["start"], report["stop"]])
        if (report["shifts"] != shifts or report["rate"] != rate or
                not 0 <= start <= q[0] <= q[-1] < stop or
                report["slots"] != sorted(selected) or
                report["status"] not in ("measured", "insufficient_margin")):
            raise ValueError("Mismatched independent clocks")
        muted.update(report["protected"])
        seen = set()
        for v in report["cells"]:
            i, t = _numbers([v["slot"], v["guide"]])
            key = i, v["method"]
            if (i not in selected or i not in report.get("examined", []) or
                    t+start != q[i] or key in seen or report["status"] != "measured"):
                raise ValueError("Invalid or duplicate observation")
            seen.add(key)
            if v["status"] != "measured":
                continue
            width = min(q[k+1]-q[k] for k in (i-1, i) if 0 <= k < n-1)
            times = _check(v, rate, shifts, width, q[i], start, stop)
            group.setdefault(key, []).append((j, times))
            if "noise_onset" in v:
                stamps = _confirm_noise(v, rate, width, q[i], start, stop)
                noise.setdefault(key, []).append((j, stamps))
    measurements = []
    for (i, method), peers in sorted(group.items()):
        trials = [t for _, times in peers for t in times]
        span = max(trials)-min(trials)
        primary = points[i].get("frame")
        status, at = "insufficient_contexts", None
        if i in muted or _protected(points[i]):
            status = "protected"
        elif span*4000 > rate:
            status = "disagreement"
        elif len(reports) >= 5 and len(peers) >= 4 and peers[0][0] == 0:
            samples = sorted(times[0] for _, times in peers)
            at = samples[(len(samples)-1)//2]
            status = ("unassigned" if primary is None else
                      "same_time" if (max(trials+[primary])-min(trials+[primary]))*4000 <= rate
                      else "separate_time")
        early = noise.get((i, method), [])
        onsets = [t for _, times in early for t in times]
        front = None
        if (at is not None and len(early) >= 4 and early[0][0] == 0
                and (max(onsets)-min(onsets))*4000 <= rate):
            # Report both clocks, especially if a level crossing is late.
            picks = sorted(z[(len(z)-1)//2] for _, z in early)
            front = picks[(len(picks)-1)//2]
        measurements.append(dict(slot=i, method=method, guide=q[i], primary=primary,
                                 noise_onset=front, noise_votes=[k for k, _ in early],
                                 votes=[k for k, _ in peers], frame=at, span_samples=span,
                                 trials=trials, status=status))
    return dict(schema="layer-audit-v1", advisory_only=True, measurements=measurements,
                counts=dict(Counter(v["status"] for v in measurements)), contexts=reports)
