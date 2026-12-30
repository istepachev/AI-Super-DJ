"""Additional stereo measurements for audition, never stretched-clock anchors.

The drum estimator may smooth out the edge or preserve a nearby instrument.
Remeasure the original recording on two seed lattices. Resolve smeared noise
with causal differences on the two channels. Keep the old time, all trials
and the status of the independent layer check. An arrival in the music alone
is not evidence that a drum played. No position is manufactured from a grid.
"""
from __future__ import annotations

from numbers import Integral

import numpy as np

from .attack_bass import bass_slope
from .attack_arbitration import conflict
from .attack_curvature import pitched_corner
from .attack_glide import glide
from .attack_noise import noise_boundary
from .attack_ramp import slope_pair
from .attack_secondary import secondary_review
from .attack_sweep import bass_sweep
from .attack_tonal import tonal_rise
from .onset_inspection import inspect_remaining
from .pulse_candidates import listen_first
from .pulse_delay import aligned
from .pulse_joint import _guard
from .pulse_native_edge import stable_source
from .pulse_spatial import local_fits, source_fronts
from .review_percussion import _check_inputs


_COARSE = frozenset(("multiband", "noise_change", "masked_waveform", "outer_transient",
                     "outer_sweep", "local_prediction"))
_CLEAR = frozenset(("difference", "spectrum", "step", "impulse", "noise"))
_PROTECTED = ("manual", "locked", "close_pair", "clipped", "chirp_fit")


def _fixed(row):
    event = row.get("event") or {}
    return bool(row.get("bass_body") or row.get("secondary_onsets")
                or any(row.get(k) or event.get(k) for k in _PROTECTED))


def _us(samples, rate):
    return abs(int(samples))*1_000_000/rate


def _broadband(pcm, anchor, rate):
    """Measure the first sustained high-frequency run, not the loudest crest.

    Each order estimates its channel direction from the following sound.
    Both local and more distant background constrain the leading edge.
    Clipping individual contributions prevents a lone spike from opening
    the gate. Retain the causal first difference as the observed sample.
    """
    pre, post = round(.010*rate), round(.006*rate)
    if anchor < pre or anchor+post > len(pcm):
        return []
    raw = pcm[anchor-pre:anchor+post].astype(float)
    obs = []
    for order in (1, 2, 4):
        slope = np.diff(raw, axis=0, n=order)
        h = pre-(order+1)//2
        past = slope[h-round(.007*rate):h-round(.002*rate)]
        body = slope[h+round(.0017*rate):h+round(.0037*rate)]
        power, axes = np.linalg.eigh(body.T@body/len(body))
        target = power[-1]
        z = (slope@axes[:, -1])**2
        bg = (past@axes[:, -1])**2
        floor = max(1.e-12, np.mean(bg))
        if target < max(1.e-7, 100*floor):
            continue
        first = h-round(.002*rate)
        width = max(3, round(.00016*rate))
        p = z[first:h+round(.0025*rate)]/target
        avg = np.convolve(np.minimum(2., p), np.ones(width)/width, "valid")
        viable = np.flatnonzero((avg[:-width] > .05) & (avg[width:] > .16))
        if not len(viable) or viable[0] == 0:
            continue
        seed = int(first+viable[0])
        noise = z[seed-round(.0015*rate):seed-round(.00023*rate)]
        cutoff = max(1.e-6, min(.015, 12*max(floor, np.median(noise)*1.8)/target))
        test = np.flatnonzero(p[:viable[0]+2*width] > cutoff)
        if not len(test):
            continue
        start = test[-1]
        for loc in test[-2::-1]:
            if start-loc > max(2, round(rate*.00010)):
                break
            start = loc
        loc = int(start+first)
        if loc > first and abs(loc-h) < .0017*rate:
            # A leading integration window can include zero samples before
            # the attack. Its left edge is not itself a measured onset.
            # Use the first above-threshold sample in the qualifying run.
            start_run = test[test >= max(start, viable[0])]
            if not len(start_run):
                continue
            onset = int(start_run[0]+first)
            obs.append(dict(order=order, frame=anchor+loc-h, seed=anchor+onset-h,
                            window=anchor+seed-h,
                            contrast_db=float(10*np.log10(target/floor))))
    return obs


def _broadband_proposal(pcm, prior, row, rate):
    if prior is None or row.get("reason") not in (
            "causal_edge", "original_stereo", "masked_waveform", "multiband"):
        return
    try:
        views = _broadband(pcm, prior, rate)
    except np.linalg.LinAlgError:
        return
    if len(views) != 3:
        return
    frames = [v["frame"] for v in views]
    seeds = [v["seed"] for v in views]
    # The envelope has to be wrong by more than the verification limit.
    # Do not let a prominent, earlier instrument displace a precise front.
    if (_us(max(frames)-min(frames), rate) > 125
            or _us(max(seeds)-min(seeds), rate) > 125
            or any(_us(t-prior, rate) <= 250 for t in frames)
            or (frames[0] < prior and row["reason"] != "causal_edge")):
        return
    return dict(frame=frames[0], method="sustained_broadband", trials=frames, views=views)


def _stereo_proposal(first, fine, prior, rate):
    a, b = first.get("frame"), fine.get("frame")
    if (a is None or b is None or first["reason"] not in _CLEAR
            or first["reason"] != fine["reason"] or _us(a-b, rate) > 125
            or (prior is not None and min(_us(t-prior, rate) for t in (a, b)) <= 250)):
        return
    for hit in (first, fine):
        power = hit["evidence"]
        if (power["innovation"] < (10 if prior is None else 20)
                or (prior is None and power["contrast"] < 1)):
            return
    return dict(frame=int(a), method=first["reason"], trials=[int(a), int(b)],
                contrast=min(hit["evidence"]["contrast"] for hit in (first, fine)),
                innovation=min(hit["evidence"]["innovation"] for hit in (first, fine)))


def _support(x, y, t, rate):
    """A second drum clock is required. Reject silent and ambiguous witnesses."""
    margin = round(.090*rate)
    if min(t, len(y)-t) < margin+round(.017*rate):
        return
    lead = x[t-margin:t+margin]

    def match(shift):
        witness = y[t+shift-margin:t+shift+margin]
        measurements = _guard(lead, witness, margin, rate)
        if not measurements:
            return
        proof = dict(matches=measurements)
        if aligned(lead, witness, margin, rate, proof, require=True):
            return proof

    original = match(0)
    if not original:
        return
    shifts = [round(rate*dt) for dt in (-.017, .017, -.0005, .0005)]
    if not any(match(n) for n in shifts):
        return dict(original, rejected_shifts=shifts)


def audition(source, guides, rows, rate, *, drums=None):
    """Report one first-listen time per slot and keep every original decision.

    All frames are local to the same uncut crop. This deliberately does not
    alter primary timing, add votes or relax any admission threshold.
    """
    g = _check_inputs(source, guides, rate, fast=True)
    if len(rows) != len(g):
        raise ValueError("Mismatched onset and guide counts")
    if drums is not None:
        if drums.shape != source.shape or np.shares_memory(drums, source):
            raise ValueError("Use a separate, aligned drum layer")
        _check_inputs(drums, g, rate, fast=True)
    rate = int(rate)
    cells = []
    eligible = np.zeros(len(rows), dtype=bool)
    spans = np.diff(g)

    def valid(i, t):
        width = int(min(spans[max(0, i-1):i+1]))
        return (isinstance(t, Integral) and not isinstance(t, bool) and
                0 <= t < len(source) and 2*abs(int(t)-int(g[i])) < width)

    for i, row in enumerate(rows):
        if (row["slot"] != i or row.get("guide", g[i]) != g[i]
                or isinstance(row.get("slot"), bool)):
            raise ValueError("Different subdivision clocks")
        prior = listen_first(row, rate)
        if prior is not None and not valid(i, prior):
            raise ValueError("Audition marker outside assigned interval")
        fixed = _fixed(row)
        cell = dict(slot=i, guide=int(g[i]), original=prior, first=prior,
                    status="protected" if fixed else "unchanged")
        cells.append(cell)
        if fixed and row.get("secondary_onsets"):
            width = int(min(spans[max(0, i-1):i+1]))
            extra = secondary_review(source, int(g[i]), width, row, prior, rate)
            if extra:
                cell["secondary_review"] = extra
        if not fixed:
            eligible[i] = prior is None or row.get("reason") in _COARSE
    independent = drums is not None and not np.array_equal(source, drums)
    candidates, bass_seeds = {}, {}
    with local_fits():
        if eligible.any():
            rough = source_fronts(source, g, rate, mask=eligible)
            for i in np.flatnonzero(eligible):
                t = rough[i]["frame"]
                prior = cells[i]["original"]
                if t is None or (prior is not None and _us(t-prior, rate) <= 250):
                    eligible[i] = False
            if eligible.any():
                fine = source_fronts(source, g, rate, mask=eligible, every_sample=True)
                for i in map(int, np.flatnonzero(eligible)):
                    if (cells[i]["original"] is None and
                            rough[i]["reason"] == fine[i]["reason"] == "spectrum" and
                            fine[i].get("frame") is not None and
                            _us(rough[i]["frame"]-fine[i]["frame"], rate) <= 125):
                        bass_seeds[i] = rough[i]["frame"]
                    proposal = _stereo_proposal(rough[i], fine[i], cells[i]["original"], rate)
                    # A separate sharp click cannot replace a bass slope.
                    if (proposal and rows[i].get("reason") == "local_prediction"
                            and proposal["method"] not in ("difference", "spectrum")):
                        continue
                    if proposal:
                        candidates[i] = proposal
        for i, cell in enumerate(cells):
            if cell["status"] == "protected":
                continue
            body = _broadband_proposal(source, cell["original"], rows[i], rate)
            if body is None:
                continue
            if i in candidates and _us(body["frame"]-candidates[i]["frame"], rate) > 250:
                cell.update(status="competing", alternatives=[candidates.pop(i), body])
            else:
                candidates.setdefault(i, body)
        # Revisit remaining cells on the raw signal. Never overwrite an
        # accepted stereo proposal or decide between competing instruments.
        for i, cell in enumerate(cells):
            if i in candidates or cell["status"] != "unchanged":
                continue
            width = int(min(spans[max(0, i-1):i+1]))
            radius = min(round(.065*rate), (width-1)//2)
            result = tonal_rise(source, int(g[i]), radius, rate, cell["original"])
            if result is not None:
                candidates[i] = result
        for i, cell in enumerate(cells):
            if i in candidates or cell["status"] != "unchanged":
                continue
            prior = cell["original"]
            if prior is not None and rows[i].get("reason") not in (
                    "original_stereo", "multiband", "masked_waveform"):
                continue
            seed = bass_seeds.get(i, prior)
            if seed is not None:
                low = bass_slope(source, seed, rate, prior)
                if low is not None:
                    candidates[i] = low
        for i, cell in enumerate(cells):
            if (i in candidates or cell["status"] != "unchanged"
                    or rows[i].get("reason") != "original_stereo"):
                continue
            prior = cell["original"]
            if prior is not None:
                later = noise_boundary(source, prior, rate, prior)
                if later is not None:
                    candidates[i] = later
        for i, cell in enumerate(cells):
            if (i in candidates or cell["status"] != "unchanged"
                    or rows[i].get("reason") not in ("original_stereo", "multiband")):
                continue
            width = int(min(spans[max(0, i-1):i+1]))
            radius = min(round(.065*rate), (width-1)//2)
            result = pitched_corner(source, int(g[i]), radius, rate, cell["original"])
            if result is not None:
                candidates[i] = result
        for i, cell in enumerate(cells):
            prior = cell["original"]
            if (i in candidates or cell["status"] != "unchanged" or prior is None
                    or rows[i].get("reason") not in
                    ("original_stereo", "multiband", "joint_stereo", "masked_waveform")):
                continue
            result = slope_pair(source, prior, rate, prior)
            if result and all(valid(i, t) for t in (result["end"], *result["trials"])):
                candidates[i] = result
        # Give an isolated falling-pitch bass transient preference over a
        # broad envelope for listening. The first detector's actual time
        # remains in original, including a different earlier instrument.
        for i, cell in enumerate(cells):
            prior = cell["original"]
            if (i in candidates or cell["status"] != "unchanged" or prior is None
                    or rows[i].get("reason") not in ("multiband", "masked_waveform")):
                continue
            width = int(min(spans[max(0, i-1):i+1]))
            radius = min(round(.065*rate), (width-1)//2)
            result = bass_sweep(source, int(g[i]), radius, rate, prior)
            if result:
                candidates[i] = result
        for i, cell in enumerate(cells):
            prior = cell["original"]
            if (i in candidates or cell["status"] != "unchanged" or prior is None
                    or rows[i].get("reason") not in
                    ("multiband", "masked_waveform", "original_stereo")):
                continue
            result = glide(source, prior, rate, prior)
            if result and all(valid(i, t) for t in result["trials"]):
                candidates[i] = result
        repeat = {i: p["frame"] for i, p in candidates.items()
                  if p["method"] not in ("sustained_broadband", "tonal_rise", "bass_slope",
                                         "noise_boundary", "curvature", "slope_pair",
                                         "bass_sweep", "glide")}
        checks = stable_source(source, g, rate, repeat) if independent and repeat else {}
    for i, proposal in candidates.items():
        t = proposal["frame"]
        if not valid(i, t):
            continue
        cell = cells[i]
        veto = conflict(source, rate, cell["original"], rows[i].get("reason"), proposal)
        if veto:
            cell.update(refused_proposal=proposal, stereo_veto=veto)
            continue
        cell.update(status="source_only", first=t, proposal=proposal)
        if not independent:
            continue
        if proposal["method"] in ("tonal_rise", "curvature"):
            check = pitched_corner if proposal["method"] == "curvature" else tonal_rise
            width = int(min(spans[max(0, i-1):i+1]))
            radius = min(round(.065*rate), (width-1)//2)
            step = round(.0005*rate)
            repeated = [check(source, int(g[i])+n, radius, rate, cell["original"])
                        for n in (-step, step)]
            if any(not v or abs(v["peak"]["centre"]-proposal["peak"]["centre"]) > 55
                   for v in repeated):
                continue
            cell["tone_rechecks"] = repeated
            times = [n for v in repeated for n in v["trials"]]
        elif proposal["method"] == "bass_slope":
            step = round(.0005*rate)
            repeated = [bass_slope(source, t+n, rate, cell["original"]) for n in (-step, step)]
            if not all(repeated):
                continue
            cell["bass_rechecks"] = repeated
            times = [n for v in repeated for n in v["trials"]]
        elif proposal["method"] == "bass_sweep":
            step = round(.0005*rate)
            width = int(min(spans[max(0, i-1):i+1]))
            radius = min(round(.065*rate), (width-1)//2)
            repeated = [bass_sweep(source, int(g[i])+n, radius, rate, cell["original"])
                        for n in (-step, step)]
            if not all(repeated):
                continue
            ends = [v["frame"]+v["length"] for p in (proposal, *repeated) for v in p["views"]]
            if ((max(ends)-min(ends))*8000 > rate or not all(valid(i, k) for k in ends)
                    or not all(valid(i, k) for run in repeated for k in run["trials"])):
                continue
            cell["sweep_rechecks"] = repeated
            times = [n for v in repeated for n in v["trials"]]
        elif proposal["method"] == "glide":
            step = round(.0005*rate)
            repeated = [glide(source, t+n, rate, cell["original"]) for n in (-step, step)]
            if not all(repeated) or not all(valid(i, k) for run in repeated for k in run["trials"]):
                continue
            cell["glide_rechecks"] = repeated
            times = [n for v in repeated for n in v["trials"]]
        elif proposal["method"] == "slope_pair":
            step = round(.0005*rate)
            repeated = [slope_pair(source, t+n, rate, cell["original"]) for n in (-step, step)]
            if not all(repeated):
                continue
            ends = [v["end"] for run in (proposal, *repeated) for v in run["views"]]
            if ((max(ends)-min(ends))*8000 > rate or not all(valid(i, k) for k in ends)
                    or not all(valid(i, k) for run in repeated for k in run["trials"])):
                continue
            cell["slope_rechecks"] = repeated
            times = [n for v in repeated for n in v["trials"]]
        elif proposal["method"] == "noise_boundary":
            step = round(.0005*rate)
            repeated = [noise_boundary(source, t+n, rate, cell["original"])
                        for n in (-step, step)]
            if not all(repeated):
                continue
            cell["noise_rechecks"] = repeated
            times = [n for v in repeated for n in v["trials"]]
        elif proposal["method"] == "sustained_broadband":
            try:
                shifted = [_broadband(source, t+n, rate)
                           for n in (-round(.00025*rate), round(.00025*rate))]
            except np.linalg.LinAlgError:
                continue
            if any(len(group) != 3 for group in shifted):
                continue
            times = [entry["frame"] for group in shifted for entry in group]
        else:
            times = checks.get(i)
        if not times:
            continue
        stamps = proposal["trials"]+times
        if _us(max(stamps)-min(stamps), rate) > 250:
            continue
        evidence = _support(source, drums, t, rate)
        if evidence:
            cell.update(status="paired_review", source_rechecks=times, drum_check=evidence)
    with local_fits():
        inspect_remaining(source, g, cells, rate, observations=rows)
    return cells
