"""Sample-by-sample checks on the original stereo audio, including quiet passages.

The observations describe local changes in the sound. They do not identify
the instrument, fill the beat map or move an existing playback anchor.
"""
from numbers import Integral

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.signal import butter

from .pulse_bass_tap import _assigned
from .pulse_spatial import _contrasts, _sharpness, _single, local_fits
from .review_percussion import _check_inputs


def _seeds(series, radius, threshold=0.):
    # The guard is outside the search. Entering the search at its edge
    # never turns a point on the slope of a peak into a new maximum.
    top = maximum_filter1d(series, radius*2+1, mode="constant", cval=0.)
    start = np.flatnonzero((series == top) & (series > threshold))
    return [int(i) for i in start if radius <= i < len(series)-radius
            and series[i-1] != series[i]]


def _events(x, centre, width, rate, filt):
    guard = round(.012*rate)
    pts = centre+np.arange(-width-guard, width+guard+1)
    strength = np.maximum.reduce([s for _, s in _contrasts(x, pts, rate, filt)])
    sharp = np.maximum.reduce(list(_sharpness(x, pts, rate)))
    seeds = set(_seeds(strength, guard)) | set(_seeds(sharp, guard, 25.))
    found = {}
    for i in sorted(seeds):
        seed = int(pts[i])
        try:
            obs = _single(x, seed, guard, guard, rate, filt, True, every_sample=True)
        except np.linalg.LinAlgError:
            continue
        if obs is None:
            continue
        frame, kind, evidence = obs
        if abs(frame-seed) > guard:
            continue
        key = (int(frame), kind)
        if key not in found:
            found[key] = dict(frame=int(frame), seed=seed, kind=kind,
                              band=evidence["band"])
    return sorted(found.values(), key=lambda event: event["frame"])


def _trials(rate):
    # The offsets include a single frame and shifts that do not divide
    # a quarter millisecond evenly. Never use a circular time shift.
    def frames(n):
        return max(1, round(n*rate/48000))

    moves = {0, 1, -1}
    for size in (13, 47, 193, 643, 1273, 24, 191, 816, 1731):
        moves.update((-frames(size), frames(size)))
    for n in sorted(moves):
        yield "move", n
    for op in ("invert", "gain", "swap", "silent"):
        yield op, 0
    for length in (1, 4, 9):
        yield "mute", round(.001*rate*length)
    for sign in (-1, 1):
        for size in (48, 144, 336, 89, 217):
            yield "core", sign*frames(size)
        for size in (3852, 5424, 11537, 5419, 15377):
            yield "other", sign*frames(size)
    for length in (4, 12):
        yield "reverse", round(.001*rate*length)


def _measure(x, at, width, rate, filt, op, n, frame):
    shift = n if op == "move" else 0
    radius = round(.3*rate)
    left, right = at-radius-shift, at+radius-shift
    if left < 0 or right > len(x):
        return None
    clip = x[left:right]
    if op == "invert":
        clip = -clip
    elif op == "gain":
        clip = clip*.66
    elif op == "swap":
        clip = clip[:, ::-1]
    elif op == "silent":
        clip = np.zeros_like(clip)
    elif op != "move":
        size = n if op in ("mute", "reverse") else round(.004*rate)
        start, stop = frame-size+1, frame+size
        if start < left or stop > right:
            return None
        clip = clip.copy()
        region = clip[start-left:stop-left]
        if op == "mute":
            region.fill(0)
        elif op == "reverse":
            region[:] = region[::-1].copy()
        else:
            offset = n if op == "other" else -n
            if start+offset < 0 or stop+offset > len(x):
                return None
            region[:] = x[start+offset:stop+offset]
    # The tested position is not passed to the detector. Keep the
    # original aperture for all movements plus both motion margins.
    events = _events(clip, radius, width+round(.037*rate), rate, filt)
    return [(e["frame"]+at-radius, e["kind"]) for e in events]


def _challenge(source, at, width, rate, filt, hit, shared):
    checks = []
    frame = hit["frame"]
    errors = [0]
    for op, n in _trials(rate):
        positive = op in ("move", "gain", "invert", "swap")
        key = op, n
        if key in shared:
            found = shared[key]
        else:
            found = _measure(source, at, width, rate, filt, op, n, frame)
            if positive or op == "silent":
                shared[key] = found
        if found is None:
            checks.append(dict(mode=op, samples=n, passed=None, near=[]))
            continue
        expected = frame+(n if op == "move" else 0)
        near = [(f-expected, method) for f, method in found
                if abs(f-expected)*4000 <= rate]
        ok = not near
        if positive:
            ok = len(near) == 1 and near[0][1] == hit["kind"]
            errors.extend(y[0] for y in near)
        checks.append(dict(mode=op, samples=n, passed=ok, near=near))
    consistent = (max(errors)-min(errors))*4000 <= rate
    passed = consistent and all(r["passed"] for r in checks)
    return dict(passed=passed, checks=checks, exact=passed and not any(errors),
                bounds=[frame+min(errors), frame+max(errors)])


def inspect_samples(source, guides, rate, *, origin=0, examine=None, verify=True):
    """Report all local changes without choosing the one closest to a grid.

    The search covers a maximum of 65 ms per side. Verification repeats
    the full search on real, shifted and damaged samples. Unverified,
    incomplete and competing observations retain their own coordinates.
    """
    if (not isinstance(origin, Integral) or isinstance(origin, bool) or origin < 0
            or type(verify) is not bool or not isinstance(source, np.ndarray)):
        raise ValueError("Invalid origin, source or verification flag")
    ticks = _check_inputs(source, guides, rate, fast=True)
    rate, origin = int(rate), int(origin)
    try:
        selected = range(len(ticks)) if examine is None else list(examine)
    except TypeError as exc:
        raise ValueError("Invalid positions") from exc
    if any(not isinstance(i, Integral) or isinstance(i, bool) or not 0 <= i < len(ticks)
           for i in selected):
        raise ValueError("Invalid positions")
    wanted = sorted(set(map(int, selected)))
    filt = butter(3, 570., fs=rate, output="sos")
    margin = round(.3*rate)
    cells = []
    skipped = []
    for i in wanted:
        at = int(ticks[i])
        if at < margin or at+margin > len(source):
            skipped.append(i)
            continue
        step = min(int(p) for p in np.diff(ticks[max(0, i-1):i+2]))
        width = min((step-1)//2, round(.065*rate))
        clip = source[at-margin:at+margin]
        with local_fits():
            events = _events(clip, margin, width, rate, filt)
            shared = {}
            for e in events:
                e["frame"] += at-margin
                e["seed"] += at-margin
                if verify:
                    proof = _challenge(source, at, width, rate, filt, e, shared)
                    bounds = proof["bounds"]
                    e["challenge"] = proof
                else:
                    bounds = [e["frame"]]*2
                e["assigned"] = _assigned(ticks, i, [v-at for v in bounds])
                if verify:
                    proof["bounds"] = [s+origin for s in bounds]
                e["seed"] += origin
                e["frame"] += origin
        stable = [e for e in events if verify and e["challenge"]["passed"] and e["assigned"]]
        cells.append(dict(slot=i, guide=at+origin, events=events,
                          verified=len(stable), competing=len(stable) > 1))
    return dict(cells=cells, skipped=skipped, examined=len(cells), advisory_only=True,
                scope="Source changes only. No classification or change of grid.")
