"""Time an already measured recurrent drum at its signed stereo edge.

Only revisit a confirmed hit with a leading observation. Search the
recording independently of the drum layer, then require a unique short and
long match at the same sample offset. A click alone cannot add an onset.
"""
import numpy as np

from .pulse_clicks import sharp_positions
from .pulse_attack_start import prior_edge, confirm_front
from .pulse_spatial import _step


def _trusted(row, rate):
    if (row.get("frame") is None or row.get("secondary_onsets")
            or row.get("reason") not in ("recurrent", "local_prediction")):
        return False
    event = row.get("event") or {}
    parent = event.get("prior") if row["reason"] == "local_prediction" else event
    if not parent or parent.get("method") != "recurrent" or not parent.get("raw_agreement"):
        return False
    if any(z.get(s) for z in (row, event, parent)
           for s in ("manual", "locked", "clipped", "close_pair", "bass_body", "chirp_fit")):
        return False
    # A tonal or low-band match cannot certify which high-frequency edge to use.
    return len({m["band"] for m in parent.get("matches", ())
                if m["band"] >= 2200 and m["corr"] >= .90 and m["gap"] >= .20
                and abs(m["lag"])*1_000_000 <= 50*rate}) >= 2


def _position(x, old, edge, rate):
    peak, start = edge["slope_peak"], edge["slope_start"]
    if min(old, peak) < .012*rate or max(old, peak)+.012*rate >= len(x):
        return
    if abs(start-old)*1_000_000 > 500*rate:
        return
    half = round(.002*rate)
    raw = x[peak-half-1:peak+half].astype(float)
    slopes = np.diff(raw, axis=0)
    levels = np.linalg.norm(slopes, axis=1)
    if levels.argmax() != half or levels[half] < 1.e-5:
        return
    estimate = _step(x, old, rate)
    if estimate is None:
        # Whitening can fail during a loud release. In that case also
        # require a distinct maximum in each channel over the noisy bed.
        for lane in abs(slopes.T):
            outside = lane[abs(np.arange(len(lane))-half) > round(.00025*rate)]
            if (abs(int(lane.argmax())-half)*1_000_000 > 50*rate
                    or lane[half] < max(.00001, 1.15*outside.max(),
                                        2.8*np.sqrt(np.mean(outside**2)))):
                return
        estimate = start
    readings = [*edge["trials"], estimate]
    if (max(readings)-min(readings))*1_000_000 > 250*rate:
        return
    return int(estimate), list(map(int, readings))


def _comparison(x, drums, peak, rate, origin):
    """Compare both channels without allowing time reversal or a sign flip."""
    delta = peak-origin
    radius = round(rate*.0025)
    if delta < radius*2+2 or delta+radius*2 >= len(drums):
        return
    proof = []
    for before, after in ((.00014, .00042), (.00036, .0014)):
        pre, post = round(before*rate), round(after*rate)
        left = np.diff(x[peak-pre-1:peak+post].astype(float), axis=0)
        right = np.diff(drums[delta-pre-radius-1:delta+post+radius].astype(float), axis=0)
        energy = np.sum(right*right, axis=1)
        means = np.cumsum(np.r_[0., energy])
        power = means[len(left):]-means[:-len(left)]
        dot = sum(np.correlate(right[:, ch], left[:, ch], "valid") for ch in range(2))
        corr = dot/np.sqrt(np.maximum(1.e-18, power*np.sum(left*left)))
        win = int(corr.argmax())
        second = np.max(corr[abs(np.arange(len(corr))-win) > round(.0002*rate)])
        if (abs(win-radius)*1_000_000 > 50*rate or corr[win] < .86
                or power[win] < 1.e-8 or corr[win]-second < .2):
            return
        proof.append(dict(lag=win-radius, correlation=float(corr[win]),
                          margin=float(corr[win]-second)))
    return proof


def refine_recurrent(source, drums, rows, rate, *, drum_start=0, beats_per_bar=4):
    """Keep the original rows intact and preserve all competing instruments."""
    if len(rows) <= 12*beats_per_bar or len(rows) > 1024:
        return rows
    wanted = {i for i, row in enumerate(rows) if _trusted(row, rate)}
    leading = {i: early for i, row in enumerate(rows)
               if (early := prior_edge(row, rate)) is not None}
    wanted.update(leading)
    if not wanted:
        return rows
    guides = [row["guide"] for row in rows]
    edges = sharp_positions(source, guides, rate, beats_per_bar=beats_per_bar)
    proposals = {}
    for edge in edges:
        i = edge["slot"]
        if i not in wanted:
            continue
        row = rows[i]
        if i in leading:
            measured = confirm_front(source, drums, leading[i], edge, rate, drum_start, _comparison)
            if measured is None:
                continue
            t, trials, proof = measured
            if (row["frame"]-t)*1_000_000 <= 250*rate:
                continue
        else:
            position = _position(source, row["frame"], edge, rate)
            if position is None:
                continue
            t, trials = position
            if abs(row["frame"]-t)*1_000_000 > 500*rate:
                continue
            proof = _comparison(source, drums, edge["slope_peak"], rate, drum_start)
        if any((t-rows[j]["frame"])*(i-j) < .026*rate for j in (i-1, i+1)
               if 0 <= j < len(rows) and rows[j].get("frame") is not None):
            continue
        if proof:
            proposals.setdefault(i, []).append((t, trials, proof, edge))
    result = list(rows)
    for i, found in proposals.items():
        if len(found) != 1:
            continue
        t, trials, proof, edge = found[0]
        prior = rows[i]
        if t == prior["frame"]:
            continue
        event = dict(method="recurring_slope", offset=int(t-guides[i]),
                     prior=prior["event"], prior_frame=int(prior["frame"]),
                     raw_agreement=True, readings=trials, stereo=proof,
                     peak=int(edge["slope_peak"]), other_slots=edge["peer_slots"])
        if i in leading:
            far, near = round(.017*rate), round(.0005*rate)
            event.update(spectral_frame=int(prior["frame"]), initial_frame=leading[i],
                         rejected_drum_shifts=[-far, -near, near, far])
        result[i] = dict(prior, frame=t, reason=event["method"], event=event)
    return result
