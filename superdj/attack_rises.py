"""Audit local stereo rises on independent searches and fail closed at edits."""
from __future__ import annotations

import numpy as np

from .attack_continuity import discontinuity
from .pulse_bass_tap import _assigned
from .pulse_rises import _local_group, _pin, _rises, _tests


def _extra_probes(rate):
    # Separate displacements from the built-in checks, scaled from 48 kHz.
    def frames(n):
        return round(n * rate / 48000)

    for n in (-1731, -1069, -639, -191, -13, -2, 2, 13, 191, 639, 1069, 1731):
        yield "move", frames(n)
    yield from (("invert", 0), ("gain", 0), ("swap", 0), ("silence", 0))
    for n in (38, 244):
        yield "mute", frames(n)
    for n in (5419, -5419, 15377, -15377):
        yield "replace", frames(n)
    for n in (-89, 89, -217, 217):
        yield "move_centre", frames(n)
    for n in (588, 98):
        yield "reverse_core", frames(n)


def _search(audio, centre, width, rate):
    """One full scan plus overlapping halves to avoid peak rank starvation.

    This routine knows neither the intervention nor the expected position.
    Additional passes may expose new contacts, never provide another vote
    for an existing contact. A cut or dropout is not a continuous landmark.
    """
    raw = _rises(audio, centre, width, rate)
    if raw is None:
        return None
    broad = _local_group(raw, rate)
    if width >= round(.070*rate):
        step = width//2
        radius = width-step+round(.003*rate)
        more = []
        for offset in (-step, step):
            hits = _rises(audio, centre+offset, radius, rate)
            if hits is None:
                return None
            more.extend(v for v in hits if abs(v["frame"]-centre) <= width
                        and not any(abs(v["frame"]-a["frame"])*4000 <= rate for a in broad))
        broad += _local_group(more, rate)
    return [v for v in broad if not discontinuity(audio, v["frame"], rate)]


def _wave(source, pos, at, mode, size, rate, extra):
    """Create one actual stereo intervention. Reject incomplete donor context."""
    if pos[0] < 0 or pos[-1] >= len(source):
        return
    if mode == "move":
        if pos[0]-size < 0 or pos[-1]-size >= len(source):
            return
        return source[pos-size]
    x = source[pos]
    if mode == "invert":
        return -x
    if mode == "gain":
        return x*(.77 if extra else .5)
    if mode == "swap":
        return x[:, ::-1]
    if mode == "silence":
        return np.zeros_like(x)
    if mode == "reverse":
        return x[::-1]
    half = size if mode in ("mute", "reverse_core") else round(.004*rate)
    selection = abs(pos-at) < half
    if selection.sum() != 2*half-1:
        return
    if mode == "mute":
        x[selection] = 0
    elif mode == "reverse_core":
        x[selection] = x[selection][::-1]
    elif mode in ("replace", "move_centre"):
        donor = pos[selection]+(size if mode == "replace" else -size)
        if donor[0] < 0 or donor[-1] >= len(source):
            return
        x[selection] = source[donor]
    else:
        raise ValueError("Unknown intervention")
    return x


def probe_rise(source, ticks, rate, slot, frame, bounds):
    """Recheck a previously observed rise. All coordinates are local samples.

    A retained positive needs one stereo estimate, a second onset-centred
    localization at the exact displaced sample and a bounded joint spread.
    Negative probes never get a positive timing allowance beyond 250 µs.
    """
    centre = int(ticks[slot])
    stride = min(int(p) for p in np.diff(ticks[max(0, slot-1):slot+2]))
    width = round(min(.1*rate, .48*stride))
    trials = _tests(rate, True)
    extra = list(_extra_probes(rate))
    data = []
    observed = list(map(int, bounds))
    if (len(observed) != 2 or not 0 <= observed[0] <= frame <= observed[1] < len(source)
            or (observed[1]-observed[0])*4000 > rate):
        raise ValueError("Invalid source rise bounds")
    for k, (mode, size) in enumerate(trials+extra):
        later = k >= len(trials)
        margin = .046 if later else .021 if k < 14 else .035
        reach = width+round(margin*rate)
        radius = reach+round((.038 if later else .035)*rate)+1
        origin = centre-radius
        pos = np.arange(origin, centre+radius)
        x = _wave(source, pos, frame, mode, size, rate, later)
        positive = mode in ("move", "invert", "swap", "gain")
        delta = size if mode == "move" else 0
        record = dict(mode=mode, samples=size, positive=positive, passed=False)
        data.append(record)
        matches = _search(x, radius, reach, rate) if x is not None else None
        if matches is None:
            record["status"] = "incomplete_context"
            continue
        close = [v for v in matches if abs(v["frame"]+origin-frame-delta)*4000 <= rate]
        record["near"] = [p["frame"]+origin for p in close]
        if not positive:
            record["passed"] = not close
        elif len(close) == 1:
            t = close[0]["frame"]
            check = _pin(x, t, rate)
            if check:
                record["pinned"] = [n+origin for n in check]
                times = [n+origin-delta for n in (*close[0]["bounds"], *check[1:])]
                observed.extend(times)
                record["passed"] = (check[0]+origin == frame+delta
                                    and (max(observed)-min(observed))*4000 <= rate)
    lo, hi = min(observed), max(observed)
    ok = all(p["passed"] for p in data) and _assigned(ticks, slot, [lo-centre, hi-centre])
    return dict(passed=bool(ok), bounds=[lo, hi], probes=data)


def audit_rises(source, ticks, rate, report, *, origin=0):
    """Attach the stricter result separately, preserving each existing decision."""
    out = []
    for row in report["cells"]:
        if row.get("frame") is None:
            continue
        i = row["slot"]
        if int(ticks[i])+origin != row["guide"]:
            raise ValueError("Different source clock")
        proof = probe_rise(source, ticks, rate, i, row["frame"]-origin,
                           [v-origin for v in row["corroborating_frames"]])
        for item in proof["probes"]:
            for name in ("near", "pinned"):
                if name in item:
                    item[name] = [v+origin for v in item[name]]
        proof["bounds"] = [v+origin for v in proof["bounds"]]
        out.append(dict(slot=i, frame=row["frame"], **proof))
    return dict(advisory_only=True, cells=out, passed=sum(item["passed"] for item in out),
                scope="verified stereo energy changes only, not assigned to a drum")
