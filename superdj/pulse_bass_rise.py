"""Cross-check a bass attack when the end of its rise is much clearer than its start."""
import numpy as np

from .pulse_corners import _spikes, _tone
from .pulse_delay import aligned
from .pulse_joint import _guard
from .pulse_side import _contained
from .pulse_spectral import stereo_fit


def _change(x, at, rate, tones, end):
    width = round(.0205*rate)
    patch = x[at-width:at+width].astype(float)
    obs = []
    for cutoff, floor in ((.875, 18.), (.91, 16.)):
        peaks = _spikes(patch, rate, cutoff)
        nearby = [(at+d, level) for d, level, axis in peaks[:2] if level >= floor
                  and min(abs(p[1]@axis) for p in tones) >= .95
                  and .00055*rate <= d and abs(at+d-end) <= .00045*rate]
        if len(nearby) != 1:
            return
        obs.append(dict(frame=nearby[0][0], power_db=nearby[0][1], cutoff_nyquist=cutoff))
    if abs(obs[1]["frame"]-obs[0]["frame"])*1.e6 <= 80*rate:
        return obs


def _estimate(x, y, at, rate, model):
    if (model.get("rise_ms", 0) < .8 or not 10 <= model.get("sensitivity_us", 0) <= 150
            or model.get("residual", 1) >= .94 or not 32000 <= rate <= 96000
            or at < .072*rate or at+.06*rate >= min(len(x), len(y))):
        return
    tones = [_tone(z, at, rate) for z in (x, y)]
    if not all(tones):
        return
    hz = [q[0] for q in tones]
    if max(hz) >= 265 or max(hz)-min(hz) > max(25., .2*min(hz)):
        return
    boundary = model["frame"]+model["rise_ms"]*rate*.001
    ending = _change(x, at, rate, tones, boundary)
    if ending:
        edge = ending[0]["frame"]
        # When most of the spectral energy is explained by one low tone,
        # resolve smaller changes. Otherwise limit the influence of bins
        # where the preceding background has little energy.
        options = dict(floor_ratio=.0005, damping=.0001) if model["residual"] < .2 else dict(floor_ratio=.06)
        fits = [stereo_fit(x, edge-round(dt*rate), rate, slope_end=edge, **options)
                for dt in (.0005, .001, .0015)]
        if any(not q or not .55 <= q["rise_ms"] <= 3.2 or q["residual"] > .94 for q in fits):
            return
    else:
        if abs(model["frame"]-at)*1.e6 <= 250*rate:
            return
        fits = [stereo_fit(x, at+round(dt*rate), rate, floor_ratio=.00075, damping=.0001)
                for dt in (0., -.0005, .0005)]
        fits.append(stereo_fit(y, at, rate, floor_ratio=.00075, damping=.0001))
        if (any(not q or q["sensitivity_us"] > 125 or q["residual"] > .9 for q in fits)
                or max(abs(q["frame"]-model["frame"]) for q in fits)*1.e6 > 150*rate):
            return
    times = [q["frame"] for q in fits]
    if (max(times)-min(times))*1.e6 > 150*rate:
        return
    t = sorted(times[:3])[1]
    if ending:
        # The free fit can borrow the previous note's energy. A constrained
        # fit returning the very same extrapolation adds no new evidence
        # against the independent stereo change points used by _combine.
        if (at != model["frame"] and model["residual"] > .74 and
                abs(t-model["frame"])*1.e6 <= 50*rate):
            return
        # For a well-conditioned original estimate, require the constrained
        # fit to explain at least as much of the recorded rise as before.
        if (at == model["frame"] and model["sensitivity_us"] <= 20.
                and min(q["residual"] for q in fits) >= model["residual"]):
            return
    if not 125*rate < abs(t-at)*1.e6 <= 750*rate:
        return
    pre = _guard(x, y, t, rate)
    if not pre:
        return
    report = dict(method="bass_envelope", matches=pre, views=fits, boundary=ending,
                  frequency_hz=hz, source_probes=3, layer_probes=0 if ending else 1)
    if (aligned(x, y, t, rate, report, require=True)
            and abs(report["broadband_delay"]["lag"])*1.e6 <= 50*rate):
        return t, report


def refine(x, y, g, rate, offset, rows, raw, proposals):
    out = list(proposals)
    index = {}
    for p in proposals:
        index.setdefault(p["slot"], []).append(p)
    for k, p in enumerate(proposals):
        i = p["slot"]
        at = p["frame"]-offset
        if (len(index[i]) != 1 or p.get("source_method") != "spectrum"
                or p.get("action") not in ("new", "additional", "refinement")
                or raw[i].get("reason") != "spectrum" or at != raw[i].get("frame")):
            continue
        row = rows[i]
        event = row.get("event") or {}
        if row.get("secondary_onsets") or row.get("bass_body") or any(
                row.get(k) or event.get(k)
                for k in ("locked", "manual", "close_pair", "clipped", "chirp_fit")):
            continue
        model = (raw[i].get("evidence") or {}).get("stereo") or {}
        result = _estimate(x, y, at, rate, model)
        if not result:
            continue
        t, detail = result
        if (p["action"] == "additional" and row.get("frame") is not None
                and abs(t+offset-row["frame"]) < .003*rate):
            continue
        if not _contained(t, i, g, rows, offset, rate, index):
            continue
        for group in ("views", "boundary"):
            for z in detail[group] or []:
                z["frame"] += offset
                if "first" in z:
                    z["first"] += offset
        times = [q["frame"] for q in detail["views"]]
        out[k] = dict(slot=i, frame=t+offset, action=p["action"], prior_frame=p["prior_frame"],
                      timing_reference="original", source_method="bass_envelope",
                      drum_method="waveform", validation=detail, trials=times, superseded=p,
                      spread_us=round((max(times)-min(times))*1.e6/rate, 3))
        index[i] = [out[k]]
    return out
