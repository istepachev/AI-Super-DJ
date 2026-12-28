"""Recheck a timed rise on the original stereo mix and the drum layer.

Only refine existing evidence. Neither gaps nor the expected beat time can
seed a detection. A delayed layer must not pull timing away from the mix.
"""
import numpy as np

from .pulse_coherence import confirm
from .pulse_cross_power import weak_partial
from .pulse_delay import aligned
from .pulse_joint import _guard
from .pulse_native_edge import clean_floor, isolated_attack, stable_source
from .pulse_partial import partial_onset
from .pulse_spatial import source_fronts


def possible(row):
    e = row.get("event") or {}
    if row.get("bass_body") or any(row.get(k) or e.get(k) for k in (
            "locked", "manual", "close_pair", "clipped", "chirp_fit", "physical_start", "proof")):
        return False
    return row.get("frame") is None or bool(e and row["reason"] in (
        "verified_ramp", "short_prediction", "local_prediction", "noise_change",
        "common_edge", "stereo_rise", "multiband", "masked_waveform"))


def _same_fit(x, y, rate):
    """Check two separate fits to a narrow-band rise under an earlier tail."""
    times = []
    for hit in (x, y):
        e = hit.get("evidence") or {}
        stereo = e.get("stereo") or {}
        if (hit["reason"] != "spectrum" or e.get("concentration", 0) < .90
                or e.get("innovation", 0) < 10 or stereo.get("sensitivity_us", 1.e6) > 150
                or stereo.get("residual", 1.) > .1):
            return
        times.append(stereo["frame"])
    if (abs(times[0]-times[1])*1.e6 <= 150*rate
            and abs(times[1]-y["frame"])*1.e6 <= 400*rate):
        return int(times[1])


def _verify(x, y, t, rate, primary, layer, u, v, fit):
    proof = {}
    if not aligned(x, y, t, rate, proof):
        return
    delay = proof.get("broadband_delay")
    if delay and abs(delay["lag"])*1.e6 > 50*rate:
        return
    wave = _guard(x, y, t, rate)
    if fit is not None:
        if wave and delay and max(abs(j-k) for j, k in zip(u, v))*1.e6 <= 250*rate:
            return dict(proof, method="waveform", matches=wave, stereo_fit=True)
        return
    close = max(abs(s-t) for s in u)*1.e6 <= 250*rate
    if wave and (close or (abs(t-u[0])*1.e6 <= 420*rate and delay)):
        return dict(proof, method="waveform", matches=wave)
    coherence = confirm(x, y, t, rate)
    if coherence:
        first = partial_onset(x, y, t, rate)
        second = weak_partial(x, y, t, rate) if first else None
        if first and second:
            return dict(proof, **coherence, partial_confirmation=first, phase_confirmation=second)
    # A strong narrow bass note may have no broadband peak. Require the
    # source itself to rise, at the same frequency, in every search.
    a, b = primary["evidence"], layer["evidence"]
    if (close and primary["reason"] == layer["reason"] == "spectrum"
            and abs(int(np.median(u))-t)*1.e6 <= 50*rate
            and min(a.get("level", 0), a.get("innovation", 0)) >= 100
            and b.get("innovation", 0) >= 1000 and a.get("peak_hz")
            and a["peak_hz"] == b.get("peak_hz") and clean_floor(y, t, rate)):
        return dict(proof, method="stereo_fit_pair", peak_hz=a["peak_hz"],
                    original_innovation=a["innovation"], layer_innovation=b["innovation"])


def timing_checks(x, y, g, rate, offset, active, frames, raw, layers):
    """Keep the original candidate and both clocks when correcting pre-echo."""
    local, direct, where = {}, {}, {}
    for i in np.flatnonzero(active):
        i = int(i)
        p, d = raw[i], layers[i]
        t, tx = d.get("frame"), p.get("frame")
        if t is None or tx is None or abs(t-tx)*1.e6 > 2500*rate:
            continue
        if d["reason"] not in ("spectrum", "difference", "noise", "step", "impulse"):
            continue
        e = d.get("evidence") or {}
        strong = (e.get("level", 0) > 1000 and e.get("innovation", 0) > 100
                  and isolated_attack(y, t, rate))
        fit = None if strong else _same_fit(p, d, rate)
        if not strong and fit is None:
            continue
        final = fit if fit is not None else t
        if not 200*rate <= abs(final+offset-frames[i])*1.e6 <= 2500*rate:
            continue
        local[i], direct[i], where[i] = t, tx, fit
    sx, sy = stable_source(x, g, rate, direct), stable_source(y, g, rate, local)
    proposals = []
    for i in sorted(set(sx) & set(sy)):
        u, v, fit = sx[i], sy[i], where[i]
        span = max(v)-min(v)
        if ((max(u)-min(u))*1.e6 > 250*rate
                or span*1.e6 > (200 if fit is not None else 50)*rate):
            continue
        t = fit if fit is not None else v[0]
        # Leakage from the separator can precede a perfectly localised
        # source attack. A projection must not move that attack ahead of
        # every source observation. The paired fit has its own onset test.
        if fit is None and (min(u)-t)*1.e6 > 125*rate:
            continue
        if 2*abs(t-g[i]) >= min(np.diff(g[max(i-1, 0):i+2]), default=0):
            continue
        proof = _verify(x, y, t, rate, raw[i], layers[i], u, v, fit)
        if not proof:
            continue
        proposals.append(dict(slot=i, frame=int(t+offset), action="isolated_rise", validation=proof,
                              source_method=raw[i]["reason"], drum_method=layers[i]["reason"],
                              prior_frame=frames[i], trials=[s+offset for s in v],
                              source_trials=[s+offset for s in u], spread_us=round(span*1.e6/rate, 3)))
    return proposals


def _settled(row, t, source_frame, rate):
    """Agreement with the mix alone can be misleading on a very short noise burst."""
    if abs(t-source_frame)*1.e6 >= 150*rate:
        return False
    prior = (row.get("event") or {}).get("prior_frame")
    # The causal change and the spectrum can sit on opposite sides of the
    # actual rise. Ask for the independent drum fit if they disagree.
    return prior is None or abs(t-prior)*1.e6 <= 250*rate


def refine(x, y, g, rate, offset, rows, raw, layers, mask, proposals):
    existing = {p["slot"]: p for p in proposals}
    frames = {}
    active = np.zeros(len(rows), dtype=bool)
    for i, row in enumerate(rows):
        if not possible(row) or raw[i].get("frame") is None:
            continue
        earlier = existing.get(i)
        if earlier and earlier["action"] not in ("new", "refinement", "ramp", "threshold"):
            continue
        t = earlier["frame"] if earlier else row.get("frame")
        if t is None or abs(t-offset-raw[i]["frame"]) > .004*rate:
            continue
        if not mask[i] and _settled(row, t, raw[i]["frame"]+offset, rate):
            continue
        frames[i] = t
        active[i] = True
    if not np.any(active):
        return proposals
    need = active & ~mask
    if need.any():
        extra = source_fronts(y, g, rate, mask=need)
        layers = [extra[i] if need[i] else layer for i, layer in enumerate(layers)]
    changes = timing_checks(x, y, g, rate, offset, active, frames, raw, layers)
    changed = set()
    accepted = []
    for p in changes:
        i = p["slot"]
        # A late layer onset cannot by itself overturn a stable original
        # measurement on a previously empty cell with an uneven floor.
        if (i in existing and rows[i].get("frame") is None
                and existing[i].get("timing_reference") == "original"
                and (p["frame"]-max(p["source_trials"]))*1.e6 > 125*rate
                and not clean_floor(y, p["frame"]-offset, rate)):
            continue
        if i in existing:
            p["superseded"] = existing[i]
            p["prior_frame"] = rows[i].get("frame")
            if p["prior_frame"] is None:
                p["action"] = "new"
        changed.add(i)
        accepted.append(p)
    return [p for p in proposals if p["slot"] not in changed]+accepted
