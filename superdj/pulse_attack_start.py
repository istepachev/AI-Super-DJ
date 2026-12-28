"""Separate a repeatable sharp leading edge from a later spectral estimate.

The tested high-frequency front and the longer rise remain linked to one
drum event. Neither a second vote nor a new hit is inferred from that link.
"""

import numpy as np

from .pulse_spatial import _residual, _shock, _step


def prior_edge(row, rate):
    """Only revisit an automatic replacement of a well supported early time."""
    if (row.get("reason") != "original_stereo" or row.get("secondary_onsets")
            or row.get("frame") is None):
        return
    event = row.get("event") or {}
    proof = event.get("proof") or {}
    prior = event.get("prior") or {}
    first = event.get("prior_frame")
    if (first is None or prior.get("method") != "multiband" or not prior.get("raw_agreement")
            or not event.get("raw_agreement") or not proof.get("validation")
            or proof.get("action") != "refinement" or proof.get("source_method") != "spectrum"
            or proof.get("timing_reference") != "original" or proof.get("drum_method") != "waveform"
            or proof.get("frame") != row["frame"] or proof.get("prior_frame") != first
            or proof.get("slot") != row["slot"] or first-row["guide"] != prior.get("offset")
            or not 500*rate < (row["frame"]-first)*1_000_000 <= 4000*rate):
        return
    if any(v.get(k) for v in (row, event, prior, proof)
           for k in ("manual", "locked", "clipped", "close_pair", "bass_body", "chirp_fit")):
        return
    if len({m["band"] for m in prior.get("matches", ())
            if m["band"] >= 2200 and m["corr"] >= .90 and m["gap"] >= .20
            and abs(m["lag"])*1_000_000 <= 50*rate}) < 2:
        return
    return int(first)


def stereo_edge(source, first, edge, rate):
    """Look for one discontinuity common to two independent local fits."""
    if abs(edge["slope_start"]-first)*1_000_000 > 500*rate:
        return
    if first < .025*rate or first+.020*rate >= len(source):
        return
    observations = list(map(int, edge["trials"]))
    if len(observations) < 4 or len(set(edge["peer_slots"])) < 3:
        return
    delta = round(.0005*rate)
    at = _step(source, first, rate)
    if at is None:
        return
    observations.append(at)
    seeds = (first, first-delta, first+delta)
    isolated = []
    for seed in seeds:
        try:
            t, strength, alone = _shock(*_residual(source, seed, rate), seed, rate)
        except np.linalg.LinAlgError:
            return
        if t is None or not np.isfinite(strength):
            return
        observations.append(t)
        isolated.append(alone)
    centre = int(np.median(observations[-3:]))
    if not all(isolated):
        # A step with a sustained plateau has a broad prediction error.
        # Its signed derivative must still be a single isolated impulse
        # at the same time in all three windows.
        start = first-round(.023*rate)
        change = np.diff(source[start-1:first+round(.015*rate)].astype(float), axis=0)
        for seed in seeds:
            u = seed-start
            try:
                t, strength, alone = _shock(*_residual(change, u, rate), u, rate)
            except np.linalg.LinAlgError:
                return
            if t is None or not alone or not np.isfinite(strength):
                return
            observations.append(t+start)
    if (max(observations)-min(observations))*1_000_000 > 250*rate:
        return
    if (abs(first-centre)*1_000_000 > 500*rate
            or abs(centre-edge["slope_peak"])*1_000_000 > 250*rate):
        return
    return centre, observations


def confirm_front(source, drums, first, edge, rate, origin, compare):
    """Reject the edge if a shifted drum layer passes the same comparison."""
    found = stereo_edge(source, first, edge, rate)
    if not found:
        return
    centre, observations = found
    peak = edge["slope_peak"]
    guard = round(.017*rate)
    small = round(.0005*rate)
    room = guard+round(.006*rate)+2
    if not room <= peak-origin < len(drums)-room:
        return
    proof = compare(source, drums, peak, rate, origin)
    if not proof:
        return
    for shift in (-guard, -small, small, guard):
        if compare(source, drums, peak, rate, origin+shift):
            return
    return centre, observations, proof
