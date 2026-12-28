"""Look for a second percussion sound after a measured rise.

A delayed cymbal can ride on a preceding drum. A pitched percussion sound
can be hidden under its bass. Require evidence in the unaltered recording
and the drum layer, in different frequency or time windows. Keep the two
observations distinct even if they occupy one clock position.
"""
import numpy as np

from .pulse_delay import aligned
from .pulse_joint import _guard
from .pulse_native_edge import stable_source
from .pulse_overlap_bass import separate_bass
from .pulse_partial import _partial_window
from .pulse_side import _contained
from .pulse_tonal_edge import _clock, _trace


def _burst(z, t, rate):
    n = round(.0009*rate)
    width = round(.018*rate)
    if t < 4 or t+width+4*n > len(z):
        return
    s = z[t-2:t+width+4*n].astype(float)
    frames = np.arange(round(.0014*rate), width)
    stamps = []
    for order, scale in ((2, 1.), (1, .75), (2, 1.3)):
        w = round(n*scale)
        y = np.diff(s[2-order:], n=order, axis=0)
        e = (y*y).sum(axis=1)
        p = np.r_[0, np.cumsum(e)]
        prev = np.maximum((p[frames]-p[frames-w])/w, 1.e-7)
        first = (p[frames+w]-p[frames])/w
        late = (p[frames+3*w]-p[frames+w])/(2*w)
        ratio = np.minimum(first, late)/prev
        j = int(np.argmax(ratio))
        if ratio[j] < (22. if order == 1 else 48.) or first[j] < .0004:
            return
        m = frames[j]
        offsets = np.arange(m-w//2, m+w//2+1)
        # Compare the two empirical levels on either side of the change.
        floor = prev[j]
        peak = .6*first[j]+.4*late[j]
        likelihood = (offsets-m)*np.log(floor/peak)+(p[offsets]-p[m])*(1./floor-1./peak)
        mark = int(offsets[np.argmin(likelihood)])
        stamps.append(dict(frame=t+mark, ratio=float(ratio[j]), order=order, width=w))
    return stamps


def _noise(x, y, t, rate):
    left = _burst(x, t, rate)
    if not left:
        return
    right = _burst(y, t, rate)
    if not right:
        return
    stamps = [obs["frame"] for obs in left+right]
    if (max(stamps)-min(stamps))*1.e6 > 125*rate:
        return
    front = sorted(stamps[:3])[1]
    if not .00125*rate <= front-t <= .016*rate:
        return
    return front, stamps[:3], dict(method="noise_burst", source=left, layer=right)


def _mid(x, y, t, rate, hz):
    if t < round(.031*rate) or t+round(.062*rate) > len(y):
        return
    traces = [_trace(x, y, t, rate, ms) for ms in (6, 12)]
    if not all(z and abs(z["peak_hz"]-hz) < 70. and z["correlation"] > .94
               and z["change_db"] > 15. and z["gain"] >= .2 for z in traces):
        return
    partials = [_partial_window(x, y, t, rate, ms) for ms in (16, 31)]
    if not all(z and abs(z["peak_hz"]-hz) < 70. and z["correlation"] >= .15 for z in partials):
        return
    clock = _clock(x, y, t, rate, hz)
    if clock:
        return dict(method="secondary_partial", partials=partials, traces=traces, scene_delay=clock)


def _supported(x, y, t, rate, proof):
    if (not aligned(x, y, t, rate, proof, require=True)
            or abs(proof["broadband_delay"]["lag"])*1.e6 > 50*rate):
        return False
    wave = _guard(x, y, t, rate)
    if not wave:
        return False
    proof["matches"] = wave
    return True


def additional(x, y, g, rate, offset, rows, raw, proposals):
    """Report at most one extra front per unresolved cell, never a new beat."""
    index = {}
    for p in proposals:
        index.setdefault(p["slot"], []).append(p)
    pending = {}
    extras = []

    def accept(i, t, trials, proof):
        if not _contained(t, i, g, rows, offset, rate, index):
            return
        if not _supported(x, y, t, rate, proof):
            return
        if proof["method"] == "noise_burst":
            for key in ("source", "layer"):
                for point in proof[key]:
                    point["frame"] += offset
        elif proof["method"] == "secondary_bass":
            for point in proof["source"]:
                point["frame"] += offset
                point["first"] += offset
        p = dict(slot=i, frame=t+offset, action="additional", prior_frame=rows[i]["frame"],
                 timing_reference="original", validation=proof, source_method=proof["method"],
                 drum_method="waveform", trials=[s+offset for s in trials],
                 spread_us=round((max(trials)-min(trials))*1.e6/rate, 3))
        extras.append(p)
        index[i] = [p]

    for i, row in enumerate(rows):
        if i in index or row.get("secondary_onsets") or row.get("bass_body"):
            continue
        event = row.get("event") or {}
        if not event or row.get("frame") is None or any(
                row.get(k) or event.get(k) for k in ("locked","manual","clipped","close_pair","chirp_fit")):
            continue
        prior = row["frame"]-offset
        hit = _noise(x, y, prior, rate)
        if hit:
            accept(i, *hit)
        if i in index or raw[i].get("reason") != "spectrum":
            continue
        t = raw[i].get("frame")
        if t is not None and abs(t-prior) <= .003*rate:
            bass = separate_bass(x, y, prior, rate)
            if bass:
                accept(i, *bass)
            continue
        e = raw[i].get("evidence") or {}
        hz = e.get("peak_hz", 0)
        if (t is None or t-prior <= .003*rate or not 300 <= hz <= 1600
                or e.get("concentration", 0) < .6 or e.get("level", 0) < 8):
            continue
        proof = _mid(x, y, t, rate, hz)
        if proof:
            pending[i] = t, proof
    if pending:
        for i, stamps in stable_source(x, g, rate, {i: p[0] for i, p in pending.items()}).items():
            if (max(stamps)-min(stamps))*1.e6 <= 125*rate:
                t, proof = pending[i]
                accept(i, t, stamps, proof)
    return extras
