"""Locate three fading copies of an attack, without voting for three drum hits.

An exact repeat interval and declining signed stereo projections are evidence
for related sounds. They cannot distinguish playing, sampling and delay FX.
Keep every time, including competing earlier readings, for listening.
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

from .source_deck_fronts import _match


def _steps(rate):
    small, large = round(.0005*rate), round(.017*rate)
    return (("original", 0), *(("shift", k) for k in (-large, -small, -1, 1, small, large)),
            ("swap", 0), ("flip", 0), ("half", 0), ("silence", 0), ("reverse", 0),
            ("cut_start", 0), ("cut_tail", 0), ("equal_level", 0))


def _levels(changes, t, rate):
    n = round(.003*rate)
    return [round(10*math.log10(1.e-20+float(np.mean(z*z))), 5)
            for z in (changes[t-n:t], changes[t:t+n])]


def _plausible(order, peak, other):
    return peak >= (.9 if order == 1 else .7) and peak-other >= .1


def _scan(ref, target, reach, rate):
    """Align the same physical sample on three different stereo views."""
    margin = round(.00025*rate)
    a, b = len(ref)//2, len(target)//2
    rows = []
    for order, start, stop in ((1, 0, 6), (1, 0, 3), (2, 1, 4)):
        lo, hi = round(start*rate/1000)-order, round(stop*rate/1000)-order
        x, y = (np.diff(w, n=order, axis=0) for w in (ref, target))
        front = x[a+lo:a+hi]
        where, peak, other = _match(y[b+lo-reach:b+hi+reach], front, margin)
        shift = where-reach
        if not rows and not _plausible(order, round(peak, 7), round(other, 7)):
            return
        obs = y[b+lo+shift:b+hi+shift]
        gain = float(np.sum(front*obs))/max(float(np.sum(front**2)), 1.e-20)
        db = 20*math.log10(max(gain, 1.e-10))
        rows.append([int(shift), round(peak, 7), round(other, 7), round(db, 5)])
        if not start and stop == 6:
            levels = [_levels(x, a-1, rate), _levels(y, b+shift-1, rate)]
    return dict(rows=rows, levels=levels)


def _require(ok):
    if not ok:
        raise ValueError("Invalid repeated-attack measurements")


def _trial(value, reach, rate):
    if value is None:
        return
    levels = value["levels"]
    rows = value["rows"]
    _require(len(levels) == 2 and len(rows) == 3)
    accepts = True
    for order, (delta, peak, other, gain) in zip((1, 1, 2), rows, strict=True):
        _require(type(delta) is int and abs(delta) <= reach
                 and all(type(v) in (float, int) and math.isfinite(v) for v in (peak, other, gain))
                 and -1 <= peak <= 1 and 0 <= other <= max(0., peak))
        accepts &= _plausible(order, peak, other) and gain <= -6.
    for pre, post in levels:
        _require(all(type(v) in (float, int) and math.isfinite(v) for v in (pre, post)))
        accepts &= post >= -80 and post-pre >= 6
    times = [r[0] for r in rows]
    if (accepts and (max(times)-min(times))*20000 <= rate
            and abs(rows[0][3]-rows[1][3]) <= 3.):
        return times


def _observe(ref, target, reach, rate):
    wide, short = round(.017*rate), round(.003*rate)
    half = len(target)//2-wide
    readings = []
    for kind, delta in _steps(rate):
        x, y = ref, target[wide-delta:len(target)-wide-delta]
        if kind == "swap":
            x, y = x[:, ::-1], y[:, ::-1]
        elif kind == "flip":
            x, y = -x, -y
        elif kind == "half":
            x, y = .5*x, .5*y
        elif kind == "silence":
            y = np.zeros_like(y)
        elif kind == "reverse":
            y = y[::-1]
        elif kind.startswith("cut_"):
            t = half+at+(short if kind == "cut_tail" else 0)
            y = y.copy()
            y[t:t+short] = 0.
        elif kind == "equal_level":
            y = y*10.**(-readings[0][2]["rows"][0][3]/20.)
        result = _scan(x, y, reach, rate)
        readings.append([kind, delta, result])
        if kind == "original":
            valid = _trial(result, reach, rate)
            if not valid:
                return
            at = valid[0]
    return readings


def _check(readings, reach, rate):
    lags, flags = [], []
    baseline = None
    for (name, move, obs), expected in zip(readings, _steps(rate), strict=True):
        _require(type(move) is int and (name, move) == expected)
        times = _trial(obs, reach, rate)
        if name == "original":
            baseline = times
        if name in {"silence", "reverse", "cut_start", "cut_tail", "equal_level"}:
            if (times or (name == "silence" and obs is not None)
                    or (name == "equal_level" and (obs is None or abs(obs["rows"][0][3]) > .01))):
                flags.append(name)
        elif not times or [t-move for t in times] != baseline:
            flags.append(name)
        else:
            lags.extend(k-move for k in times)
    if flags or not lags or (max(lags)-min(lags))*20000 > rate:
        return
    return (min(lags), max(lags)), readings[0][2]["rows"][0][3]


def _clock(guides, width, reference, rate):
    _require(len(guides) == 3 and all(type(t) is int and t >= 0 for t in guides)
             and type(width) is int and type(rate) is int and type(reference) is int
             and 16000 <= rate <= 192000 and width >= .05*rate
             and all(v-u >= width for u, v in zip(guides, guides[1:]))
             and 2*abs(reference-guides[0]) < width)


def decide(links, guides, width, reference, rate):
    """Both the direct path and the path through the middle copy must agree."""
    _clock(guides, width, reference, rate)
    _require(len(links) == 3)
    reach = (width-1)//2
    results = [_check(link, reach, rate) for link in links]
    if not all(results):
        return dict(status="control_failed")
    (mid, ab), (end, ac), (again, bc) = results
    middle = [v+guides[1] for v in mid]
    final = [v+guides[2] for v in (*end, *again)]
    guard = reach+2*round(.009*rate)+round(.017*rate)
    _require(guides[1]-reference > guard and guides[2]-max(middle) > guard)
    residual = max(abs(q-2*p+reference) for q in final for p in middle)
    if ((max(final)-min(final))*20000 > rate or residual*4000 > rate
            or abs(ac-ab-bc) > 3.):
        return dict(status="inconsistent")
    return dict(status="fading_repeat", first=reference, middle=middle,
                last=[min(final), max(final)], projection_db=[ab, ac, bc],
                spacing_error=residual, advisory_only=True, cleared=False)


def inspect(stereo, guides, width, reference, rate, *, origin=0):
    """Hold only three bounded windows. Never transfer an onset or its class."""
    if (stereo.ndim != 2 or stereo.shape[1] != 2 or stereo.dtype.kind != "f"
            or type(origin) is not int or origin < 0):
        raise ValueError("Expected floating-point stereo with a source origin")
    _clock(guides, width, reference, rate)
    reach = (width-1)//2
    arm = round(.009*rate)
    pad = round(.017*rate)+arm+reach

    def crop(t, length):
        i = t-origin
        if i < length or i+length >= len(stereo):
            return
        x = stereo[i-length:i+length+1].astype(float)
        _require(np.isfinite(x).all())
        return x

    if guides[1]-reference <= pad+arm:
        return "boundary"
    a = crop(reference, arm)
    b = crop(guides[1], pad)
    c = crop(guides[2], pad)
    if any(v is None for v in (a, b, c)):
        return "boundary"
    ab = _observe(a, b, reach, rate)
    if not ab:
        return "no_first_repeat"
    ac = _observe(a, c, reach, rate)
    if not ac:
        return "no_second_repeat"
    middle = guides[1]+ab[0][2]["rows"][0][0]
    if guides[2]-middle <= pad+arm+rate//20000:
        return "boundary"
    b_ref = crop(middle, arm)
    bc = _observe(b_ref, c, reach, rate)
    if not bc:
        return "no_cross_check"
    return [ab, ac, bc]


def windows(guides, anchors, rate):
    """Use each independent reference once per spacing, including internal subdivisions."""
    _require(type(rate) is int and 16000 <= rate <= 192000 and len(guides) >= 2
             and all(type(v) is int and v >= 0 for v in guides)
             and all(a < b for a, b in zip(guides, guides[1:])))
    widths = [min(abs(t-guides[k]) for k in (i-1, i+1) if 0 <= k < len(guides))
              for i, t in enumerate(guides)]
    for slot, at in anchors:
        _require(type(slot) is int and type(at) is int and 0 <= slot < len(guides) and at >= 0)
        for stride in (1, 2, 3, 4):
            if slot+2*stride >= len(guides):
                break
            cells = [slot+i*stride for i in range(3)]
            width = min(widths[i] for i in cells)
            yield [slot, stride, at], [guides[i] for i in cells], width


def scan(stereo, guides, anchors, rate, *, origin=0):
    """Bindings and complete probe results for the proposed links, including failures."""
    data = []
    for key, marks, width in windows(guides, anchors, rate):
        at = key[2]
        if width < .05*rate or 2*abs(at-marks[0]) >= width:
            record = "ineligible"
        else:
            record = inspect(stereo, marks, width, at, rate, origin=origin)
        data.append([key, record])
    return data


def score(guides, anchors, rate, data):
    tally, details = Counter(), []
    for (key, marks, width), (stored, record) in zip(windows(guides, anchors, rate), data, strict=True):
        _require(key == stored and all(type(v) is int for v in stored))
        slot, stride, at = key
        eligible = width >= .05*rate and 2*abs(at-marks[0]) < width
        if isinstance(record, str):
            _require(record in {"boundary", "no_first_repeat", "no_second_repeat",
                                "no_cross_check", "ineligible"} and (record == "ineligible") != eligible)
            tally[record] += 1
            continue
        _require(eligible)
        verdict = decide(record, marks, width, at, rate)
        tally[verdict["status"]] += 1
        details.append(dict(slot=slot, step=stride, **verdict))
    return dict(counts=dict(tally), details=details, advisory_only=True,
                cleared=False, playback_changed=False)


def first_crop(stereo, guides, rows, rate, origin):
    """Inspect only the first unpadded source excerpt. Leave all primary decisions alone."""
    anchors = [[i, int(row["frame"])+origin] for i, row in enumerate(rows)
               if not row.get("clipped") and row.get("frame") is not None]
    clock = [int(g)+origin for g in guides]
    data = scan(stereo, clock, anchors, rate, origin=origin)
    result = score(clock, anchors, rate, data)
    return dict(result, start=origin, stop=origin+len(stereo),
                checks=[v for v in data if not isinstance(v[1], str)])
