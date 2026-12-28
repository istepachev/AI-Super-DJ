"""Preserve an independently supported onset during late stereo analysis.

An extra spectral or noise measurement is a hypothesis, not a vote. In a
short gap a decaying previous stroke biases a smooth rise fit towards its
tail. Conversely, an accompanying pitched line can push a stereo estimate
past the onset. Keep the prior timestamp when *other* evidence corroborates
it. This step only declines a replacement. It cannot create an observation.
"""

from .pulse_native_edge import isolated_attack


def _tone_agrees(event, layer, prior, rate):
    fit = event.get("tone_fit") or {}
    views = [fit.get(k) or {} for k in ("source", "layer")]
    if (layer.get("reason") != "spectrum" or layer.get("frame") is None
            or abs(layer["frame"]-prior)*1.e6 > 125*rate):
        return False
    hz = [view.get("frequency_hz", 0) for view in views]
    band = (layer.get("evidence") or {}).get("peak_hz", 0)
    return (min(hz) > 0 and max(hz) < 1.05*min(hz) and abs(band-hz[0]) < .2*hz[0]
            and max(v.get("sensitivity_us", 1.e6) for v in views) <= 50
            and all("rise_ms" in v for v in views) and "shift" in fit
            and abs(views[0]["rise_ms"]-views[1]["rise_ms"]) < .125
            and abs(fit["shift"])*1.e6 <= 125*rate)


def _sweep_agrees(event, change, prior, rate):
    earlier = event.get("prior") or {}
    if (earlier.get("method") != "sweep" or "prior_frame" not in event
            or change["action"] != "isolated_rise"
            or change.get("source_method") != "spectrum"
            or change.get("drum_method") != "spectrum"
            or not change.get("validation", {}).get("stereo_fit")):
        return False
    candidate = change["frame"]
    sweep = earlier.get("sweep") or {}
    if sweep.get("rise_db", 0) < 18. or not 0 < sweep.get("offset", 0):
        return False
    # The pitch change near the rise is independent of the spectral fit.
    body = event["prior_frame"]+sweep["offset"]
    return (0 < (prior-candidate)*1.e6 <= 1000*rate
            and abs(body-prior)*1.e6 <= 250*rate
            and abs(body-prior) < abs(body-candidate)
            and event.get("stereo_correlation", 0.) > .98
            and event.get("spread_samples", rate)*1.e6 <= 150*rate)


def _clean_agreement(row, p, source, layer, t, rate):
    evidence = layer.get("evidence") or {}
    if (abs(t-layer["frame"])*1.e6 > 125*rate
            or min(evidence.get("level", 0), evidence.get("innovation", 0)) < 1000):
        return False
    if row["reason"] == "masked_waveform" and layer["reason"] == source.get("reason") == "spectrum":
        a = (source.get("evidence") or {}).get("difference") or {}
        b = evidence.get("stereo") or {}
        if not a or not b:
            return False
        return (max(abs(s["frame"]-t) for s in (a, b))*1.e6 <= 125*rate
                and a["residual"] <= .15 and b["residual"] <= .05
                and abs(a["rise_ms"]-b["rise_ms"]) < .25)
    if row["reason"] == "multiband" and layer["reason"] == source.get("reason") == "noise":
        # Do not let a single background noise change overrule the
        # exact high-band agreement of a short, broadband drum hit.
        high = {v["band"] for v in row["event"].get("matches", [])
                if v["band"] > 2000 and v["lag"] == 0 and v["corr"] >= .9}
        return (len(high) >= 2 and evidence.get("origins", 0) >= 3
                and abs(p["frame"]-row["frame"])*1.e6 <= 250*rate)
    return False


def keep_prior(row, p, source, layer, drums, rate, offset):
    """Return true only for conflicts with the current replacement."""
    prior = row.get("frame")
    if (prior is None or prior != p.get("prior_frame") or p["action"] == "additional"
            or not row.get("event") or layer.get("frame") is None):
        return False
    t = prior-offset
    event = row["event"]
    if row["reason"] == "verified_ramp":
        if _sweep_agrees(event, p, prior, rate):
            return True
        return (p.get("source_method") == "noise"
                and _tone_agrees(event, layer, t, rate))
    if (p["action"] == "refinement" and p.get("drum_method") == "waveform"
            and p.get("timing_reference") == "original"):
        return (_clean_agreement(row, p, source, layer, t, rate)
                and isolated_attack(drums, t, rate))
    return False
