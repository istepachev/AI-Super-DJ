"""More source-only challenges for sample events, including competing ones.

No event is selected by distance to a guide. The initial scan is unchanged.
Every retained event must pass all 50 original tests plus 20 additional
tests as one joint signed range. An out-of-bounds test is not a pass.
"""

from __future__ import annotations

from numbers import Integral

import numpy as np
from scipy.signal import butter

from .pulse_bass_tap import _assigned
from .pulse_sample_search import _seeds, _trials, inspect_samples
from .pulse_spatial import _contrasts, _sharpness, _single, local_fits


def challenges(rate):
    # The extra sample displacements refer to 48 kHz recordings. Round
    # once at the native rate and do not count a duplicate twice.
    more = [(op, sign*n) for op, sizes in (
        ("move", (2, 11, 127, 1207, 1639)), ("core", (74, 273)),
        ("other", (7709, 13213))) for n in sizes for sign in (-1, 1)]
    more.extend((("mute", 144), ("reverse", 288)))
    return tuple(dict.fromkeys([*_trials(rate), *((op, round(n*rate/48000))
                                                  for op, n in more)]))


def _edit(x, at, rate, op, n, frame):
    radius = round(.3*rate)
    shift = n if op == "move" else 0
    left, right = at-radius-shift, at+radius-shift
    if left < 0 or right > len(x):
        return None
    clip = x[left:right]
    if op == "move":
        return clip
    if op == "invert":
        return -clip
    if op == "gain":
        return clip*.66
    if op == "swap":
        return clip[:, ::-1]
    if op == "silent":
        return np.zeros_like(clip)
    if op not in ("core", "other", "mute", "reverse"):
        raise ValueError("Unknown source test")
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
    return clip


def _full_seeds(x, width, rate, filt):
    # Exactly the same aperture, padding and peak suppression as the
    # unmodified search in pulse_sample_search._events.
    guard = round(.012*rate)
    reach = width+round(.037*rate)+guard
    pts = round(.3*rate)+np.arange(-reach, reach+1)
    strength = np.maximum.reduce([s for _, s in _contrasts(x, pts, rate, filt)])
    sharp = np.maximum.reduce(list(_sharpness(x, pts, rate)))
    choices = set(_seeds(strength, guard)) | set(_seeds(sharp, guard, 25.))
    return [int(pts[i]) for i in sorted(choices)]


def _match(clip, seeds, possible, rate, filt):
    # The original detector discards every result farther than 12 ms
    # from its own seed. After a full independent search, skip only fits
    # that provably cannot reach ANY reference within 250 us. The reference
    # time is not an input to _single or to the full search.
    guard = round(.012*rate)
    found = {}
    for seed in seeds:
        if all((abs(seed-t)-guard)*4000 > rate for t in possible):
            continue
        try:
            obs = _single(clip, seed, guard, guard, rate, filt, True, every_sample=True)
        except np.linalg.LinAlgError:
            continue
        if obs is not None and abs(obs[0]-seed) <= guard:
            found[int(obs[0]), obs[1]] = None
    return sorted(found, key=lambda p:p[0])


def _observe(x, at, width, rate, filt, op, n, hits):
    """Reuse the full search only for identical transformations of the clip."""
    shared = op in ("move", "gain", "swap", "invert", "silent")
    shift = n if op == "move" else 0
    expected = [r["frame"]-at+round(.3*rate)+shift for r in hits]
    found = None
    for hit, t in zip(hits, expected, strict=True):
        if not shared or found is None:
            clip = _edit(x, at, rate, op, n, hit["frame"])
            if clip is None:
                yield None
                continue
            seeds = _full_seeds(clip, width, rate, filt)
            found = _match(clip, seeds, expected if shared else [t], rate, filt)
        yield [(p-t, kind) for p, kind in found if abs(p-t)*4000 <= rate]


def _trial(x, at, width, rate, filt, events, full):
    lo = [0]*len(events)
    hi = lo.copy()
    tests = challenges(rate)
    evidence = [[] for _ in events]
    failed = set()
    for op, n in tests:
        selected = [i for i in range(len(events)) if full or i not in failed]
        if not selected:
            break
        hits = [events[i] for i in selected]
        outcomes = _observe(x, at, width, rate, filt, op, n, hits)
        positive = op in ("move", "invert", "swap", "gain")
        for i, near in zip(selected, outcomes, strict=True):
            if near is None:
                ok = None
            elif positive:
                ok = len(near) == 1 and near[0][1] == events[i]["kind"]
                if near:
                    lo[i] = min(lo[i], min(y[0] for y in near))
                    hi[i] = max(hi[i], max(y[0] for y in near))
            else:
                ok = not near
            if not ok or (hi[i]-lo[i])*4000 > rate:
                failed.add(i)
            evidence[i].append([op, n, near, ok])
    for i, e in enumerate(events):
        complete = len(evidence[i]) == len(tests)
        e["audit"] = dict(complete=complete, passed=complete and i not in failed,
                          bounds=[e["frame"]+lo[i], e["frame"]+hi[i]], checks=evidence[i])


def sample_review(source, guides, rate, *, origin=0, examine=None, full=True):
    """Inspect all candidate contacts. The fast refusal path only shortens failures."""
    if (type(full) is not bool or isinstance(rate, bool) or not isinstance(rate, Integral)
            or not 16000 <= rate <= 192000):
        raise ValueError("Invalid sample review conditions")
    rate = int(rate)
    base = inspect_samples(source, guides, rate, origin=0, examine=examine, verify=False)
    if not isinstance(origin, Integral) or isinstance(origin, bool) or origin < 0:
        raise ValueError("Invalid source origin")
    origin = int(origin)
    ticks = np.asarray(guides, dtype=np.int64)
    filt = butter(3, 570., fs=rate, output="sos")
    for cell in base["cells"]:
        i, at = cell["slot"], cell["guide"]
        sep = min(int(p) for p in np.diff(ticks[max(0, i-1):i+2]))
        width = min((sep-1)//2, round(.065*rate))
        events = cell["events"]
        with local_fits():
            _trial(source, at, width, rate, filt, events, full)
        for event in events:
            test = event["audit"]
            event["assigned"] = _assigned(ticks, i, [v-at for v in test["bounds"]])
            test["bounds"] = [s+origin for s in test["bounds"]]
            event["frame"] += origin
            event["seed"] += origin
        stable = sum(1 for e in events if e["audit"]["passed"] and e["assigned"])
        cell.update(guide=at+origin, verified=stable, competing=stable > 1)
    return dict(base, tests_per_event=len(challenges(rate)), complete_failures=full)
