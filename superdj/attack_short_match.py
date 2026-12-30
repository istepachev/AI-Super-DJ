"""Short recurring fronts in a single recording.

Early notes can recur within a bar even if the arrangements differ after
ten milliseconds. Compare the signed stereo slopes and curvature on the
attack and following sound separately. Report only a listening marker.
Another occurrence of a sound does not prove its instrument or its onset.
"""
from __future__ import annotations

import math

import numpy as np

from .source_deck_fronts import _match


def _readings(ref, target, reach, rate):
    """Align the reference front with all positions in the target cell."""
    ms = rate/1000.
    ref_mid = len(ref)//2
    mid = len(target)//2
    margin = round(.25*ms)
    rows = []
    for order in (1, 2):
        a = np.diff(ref, n=order, axis=0)
        b = np.diff(target, n=order, axis=0)
        for t1, t2 in ((-.5, 10), (0, 4), (4, 9.5)):
            lo = round(ms*t1)-order
            hi = round(ms*t2)-order
            at, score, rival = _match(b[mid+lo-reach:mid+hi+reach],
                                      a[ref_mid+lo:ref_mid+hi], margin)
            # Cheap first rejection. No incomplete row can support a transfer.
            if not rows and score < .82:
                return
            rows.append([int(at-reach), round(score, 7), round(rival, 7)])
        if order == 1:
            def energy(x, centre):
                r = round(3*ms)
                w = x[centre-1-r:centre-1+r].reshape(2, r, 2)
                return [round(10*math.log10(1.e-16+float(p)), 4)
                        for p in (w*w).mean(axis=(1, 2))]
            gains = [energy(a, ref_mid), energy(b, mid+rows[0][0])]
    return [rows, gains]


def _judge(observation, reach, rate):
    if observation is None:
        return "absent"
    rows, levels = observation
    if len(rows) != 6 or len(levels) != 2:
        raise ValueError("Missing short-window reading")
    for pos, cc, rival in rows:
        if (type(pos) is not int or abs(pos) > reach or
                not all(type(v) in (float, int) and -1 <= v <= 1 for v in (cc, rival))
                or rival < 0 or rival > cc):
            raise ValueError("Invalid signed correlation")
    for pre, post in levels:
        if not all(type(v) in (int, float) and math.isfinite(v) for v in (pre, post)):
            raise ValueError("Invalid level")
    if any(post-pre < 6 or post < -80 for pre, post in levels):
        return "no_rise"
    short = [rows[k] for k in (0, 1, 3, 4)]
    if (any(cc < threshold or cc-rival < .08
            for (_, cc, rival), threshold in zip(short, (.82, .82, .55, .55))) or
            (max(v[0] for v in short)-min(v[0] for v in short))*4000 > rate):
        return "weak"
    times = [d for d, _, _ in rows]
    if ((max(times)-min(times))*1000000 > 50*rate or
            any(cc < threshold or cc-rival < .10
                for (_, cc, rival), threshold in zip(rows, (.86,)*3+(.70,)*3))):
        return "partial"
    return "match"


def _trials(rate):
    step, wide = round(.0005*rate), round(.017*rate)
    return (("original", 0), *(("shift", k) for k in (-wide, -step, -1, 1, step, wide)),
            ("swap", 0), ("flip", 0), ("half", 0), ("silence", 0),
            ("reverse", 0), ("erase_lead", 0), ("erase_body", 0))


def _probe(ref, target, reach, rate, at, kind, delta):
    margin = round(.017*rate)
    x = target[margin-delta:len(target)-margin-delta]
    if kind == "swap":
        x, ref = x[:, ::-1], ref[:, ::-1]
    elif kind == "flip":
        x, ref = -x, -ref
    elif kind == "half":
        x = x*.5
    elif kind == "silence":
        x = np.zeros_like(x)
    elif kind == "reverse":
        x = x[::-1]
    elif kind in ("erase_lead", "erase_body"):
        t = len(x)//2+at
        begin, end = ((-.5, 4) if kind == "erase_lead" else (4, 10))
        x = x.copy()
        x[t+round(begin*rate/1000):t+round(end*rate/1000)] = 0.
    return _readings(ref, x, reach, rate)


def observe(source, guide, width, reference, rate):
    """Input times are in source samples, independent of any mix clock."""
    if (any(type(v) is not int for v in (guide, width, reference, rate))
            or rate < 32000 or rate > 192000 or width < .05*rate or
            source.ndim != 2 or source.shape[1] != 2):
        raise ValueError("Invalid coordinates for short recurrence")
    reach = (width-1)//2
    r = round(.012*rate)
    span = reach+r+round(.017*rate)
    if (reference-r < 0 or reference+r >= len(source) or guide-span < 0
            or guide+span >= len(source) or abs(guide-reference) <= span+r):
        return "boundary"
    ref = source[reference-r:reference+r+1].astype(float)
    target = source[guide-span:guide+span+1].astype(float)
    if not (np.isfinite(ref).all() and np.isfinite(target).all()):
        raise ValueError("Nonfinite stereo")
    first = _probe(ref, target, reach, rate, None, "original", 0)
    status = _judge(first, reach, rate)
    if first is None:
        return
    records = [["original", 0, first]]
    if status == "match":
        for kind, delta in _trials(rate)[1:]:
            obs = _probe(ref, target, reach, rate, first[0][0][0], kind, delta)
            records.append([kind, delta, obs])
    return records


def verify(records, width, rate):
    reach = (width-1)//2
    if records is None or records == "boundary":
        return {"status": "boundary" if records else "absent"}
    if not records or records[0][:2] != ["original", 0] or records[0][2] is None:
        raise ValueError("Missing baseline")
    first = records[0][2]
    base = _judge(first, reach, rate)
    at = first[0][0][0]
    if base != "match":
        if len(records) != 1:
            raise ValueError("Unexpected control readings")
        return {"status": base, "offset": at}
    failed, times = [], []
    for (kind, delta, observation), required in zip(records, _trials(rate), strict=True):
        if (kind, delta) != required:
            raise ValueError("Displaced or incomplete test")
        status = _judge(observation, reach, rate)
        if kind in {"silence", "reverse", "erase_lead", "erase_body"}:
            if status == "match":
                failed.append([kind, delta])
        elif status == "match":
            times.extend(t-delta for t, _, _ in observation[0])
        else:
            failed.append([kind, delta])
    if (max(times)-min(times))*4000 > rate:
        failed.append(["spread", 0])
    return dict(status="refused" if failed else "repeated", offset=at,
                bounds=[min(times), max(times)], failed=failed)


def arbitrate(evidence, rate):
    """Do not resolve a dispute by picking the loudest or nearest reference."""
    possible = [m for m in evidence if m["status"] in ("partial", "repeated", "refused")]
    if not possible:
        return {"status": "unconfirmed"}
    times = [t for m in possible for t in m.get("bounds", [m["offset"]])]
    if (max(times)-min(times))*4000 > rate:
        return dict(status="conflict", bounds=[min(times), max(times)])
    if not any(m["status"] == "repeated" for m in possible):
        return {"status": "incomplete"}
    return dict(status="recurrent_contact", bounds=[min(times), max(times)],
                offset=next(m["offset"] for m in possible if m["status"] == "repeated"))
