"""Source controls used for a long stereo programme, available for preview.

Only a measured percussion attack can nominate a new interior control.
Other notes, gaps, ambiguous overlaps and the two boundary samples retain
their clocks. A nomination still requires independent timing and mix checks.
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
from numbers import Integral


def _sample(n):
    if not isinstance(n, Integral) or isinstance(n, bool):
        raise ValueError("Expected integer samples")
    return int(n)


def _clocks(source, shared, rate):
    rate = _sample(rate)
    x, y = [list(map(_sample, z)) for z in (source, shared)]
    if (not 16000 <= rate <= 192000 or len(x) != len(y) or len(x) < 5 or (len(x)-1) % 4
            or any(t[0] < 0 or any((b-a)*1000 <= 54*rate for a, b in zip(t, t[1:]))
                   for t in (x, y))):
        raise ValueError("Expected matching, positive sixteenth intervals with closing boundaries")
    return x, y, rate


def _repeated(eligible, slot, rate):
    """Four distinct cycles, a joint span and at least four beats of history."""
    delta = eligible[slot]
    width = min(abs(delta), rate//4000)
    peers = [(offset, i) for i, offset in eligible.items()
             if (i-slot) % 4 == 0 and abs(offset-delta) <= width]
    for anchor, _ in sorted(peers):
        if not anchor <= delta <= anchor+width:
            continue
        indices = sorted(i for offset, i in peers if anchor <= offset <= anchor+width)
        if len(indices) >= 4 and indices[-1]-indices[0] >= 16:
            return indices
    return []


def _ratio(x, y, current, slot, phase):
    """Bound both adjacent local stretch ratios, including earlier decisions."""
    i = slot
    a, b = y[i]-y[i-1], y[i+1]-y[i]
    maximum = max(Fraction(96, 1000), abs(Fraction(x[i]-x[i-1], a)-1),
                  abs(Fraction(x[i+1]-x[i], b)-1))
    u, v = x[i]+phase-current[i-1], x[i+1]-x[i]-phase
    return u, v, max(abs(Fraction(u, a)-1), abs(Fraction(v, b)-1)) <= maximum+Fraction(1, 100000)


def propose(source, shared, hits, listening, rate, *, origin=0, protected=()):
    """Return a review-only clock. Both grids have one extra closing sample.

    hits and listening are the local primary and audition tables from the
    same crop. origin is that crop's first frame on the source timeline.
    protected uses zero-based subdivision IDs on the full declared clock.
    """
    x, y, rate = _clocks(source, shared, rate)
    origin = _sample(origin)
    protected = list(map(_sample, protected))
    if (not 0 <= origin <= x[0] or len(set(protected)) != len(protected) or
            any(not 0 <= i < len(x)-1 for i in protected)):
        raise ValueError("Invalid origin or protected controls")
    reserved = set(protected)
    clean, flags, witnesses = {}, {}, {}
    for i, (tick, h, choice) in enumerate(zip(x[:-1], hits, listening, strict=True)):
        if any(_sample(p["slot"]) != i or _sample(p["guide"])+origin != tick for p in (h, choice)):
            raise ValueError("Attack and guide clocks differ")
        event = h.get("event") or {}
        if i in reserved or any(z.get(k) for z in (h, event) for k in ("manual", "locked")):
            flags[i] = "protected"
        elif not event or h.get("frame") is None:
            flags[i] = "unconfirmed"
        elif h.get("clipped") or event.get("clipped"):
            flags[i] = "clipped"
        elif h.get("secondary_onsets") or event.get("close_pair") or h.get("close_pair"):
            flags[i] = "competing"
        else:
            offset = _sample(h["frame"])+origin-tick
            if (not isinstance(event.get("method"), str) or not event["method"]
                    or "offset" in event and _sample(event["offset"]) != offset):
                raise ValueError("Inconsistent original observation")
            clean[i] = offset
    flags[0] = "opening"
    current = x.copy()
    chosen, rows = [], []
    for i in range(len(x)-1):
        decision = flags.get(i)
        if decision is None:
            d = clean[i]
            if abs(d)*1000 > (8 if i % 4 == 0 else 6)*rate:
                if abs(d)*2000 > 23*rate:
                    decision = "native_phase"
                else:
                    peers = _repeated(clean, i, rate)
                    if peers:
                        witnesses[i] = peers
                    else:
                        decision = "no_repeated_phase"
            if decision is None and listening[i]["status"] == "paired_review":
                if abs(_sample(listening[i]["first"])-_sample(hits[i]["frame"]))*4000 > rate:
                    decision = "different_instrument"
            if decision is None:
                a, b, allowed = _ratio(x, y, current, i, d)
                if not allowed or min(a, b)*1000 <= 54*rate:
                    decision = "stretch"
                else:
                    current[i] += d
                    chosen.append([i, d, hits[i]["event"]["method"]])
                    decision = "supported"
        rows.append(decision)
    return dict(schema="percussion-controls-v1", advisory_only=True, playback_changed=False,
                source_frames=current, target_frames=y, selected=chosen, decisions=rows,
                repeated=[[i, witnesses[i]] for i in sorted(witnesses)],
                counts=dict(Counter(rows)))
