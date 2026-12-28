"""Cross-check a noisy percussion onset against an independently isolated layer."""
import numpy as np
from scipy.signal import butter, sosfiltfilt

from .pulse_delay import aligned
from .pulse_joint import _guard
from .pulse_side import _contained


def _change(energy, p, rate, floor, body):
    # Compare each possible split using the entire same patch of audio.
    # A finite ramp and an abrupt jump are both allowed. A high level does
    # not imply an early start if the preceding noise has similar power.
    ticks = np.arange(-round(.0025*rate), round(.003*rate))
    target = energy[p+ticks]
    reach = round(.0016*rate)
    age = np.arange(ticks[0]-reach+1, ticks[-1]+reach+2)
    best = None
    for rise in (.00005, .00035, .001, .0017, .0024):
        profile = floor+(body-floor)*np.clip(age/(rise*rate), 0., 1.)**2
        score = np.correlate(1./profile, target, mode="valid")
        cs = np.r_[0., np.cumsum(np.log(profile))]
        score += cs[len(ticks):]-cs[:-len(ticks)]
        k = int(score.argmin())
        proposal = (float(score[k]), reach-k, rise)
        if best is None or proposal < best:
            best = proposal
    if abs(best[1]) < reach:
        return best[1], best[2]


def _view(z, centre, rate, order):
    if order:
        probe = np.diff(z, n=order, axis=0)/2**order
        p = centre-order//2
    else:
        probe = sosfiltfilt(butter(7, .625, btype="high", output="sos"), z, axis=0)
        p = centre
    past = probe[p-round(.009*rate):p-round(.00275*rate)]
    fresh = probe[p+round(.001*rate):p+round(.003*rate)]
    _, axes = np.linalg.eigh(fresh.T@fresh)
    axis = axes[:, -1]
    floor = max(1.e-14, float(np.mean((past@axis)**2)))
    body = float(np.mean((fresh@axis)**2))
    if body < max(1.e-9, 250*floor):
        return
    move = _change((probe@axis)**2, p, rate, floor, body)
    if move is not None:
        return move[0], float(10*np.log10(body/floor)), move[1]


def _locate(x, y, at, rate):
    pre, post = round(.011*rate), round(.007*rate)
    if at < pre or at+post > min(len(x), len(y)):
        return
    src = x[at-pre:at+post].astype(float)
    obs = []
    for order in (8, 16, 0):
        pos = _view(src, pre, rate, order)
        if not pos:
            return
        obs.append(pos)
    if min(obs[0][1], obs[1][1]) < 32 or obs[-1][1] < 28:
        return
    if min(z[2] for z in obs) < .001:
        return
    moves = [z[0] for z in obs]
    if (max(moves)-min(moves))*1.e6 > 150*rate:
        return
    step = sorted(moves)[1]
    layer = _view(y[at-pre:at+post].astype(float), pre, rate, 0)
    if not layer or layer[2] < .001:
        return
    if (max(moves+[layer[0]])-min(moves+[layer[0]]))*1.e6 > 250*rate:
        return
    t = at+step
    wave = _guard(x, y, t, rate)
    if not wave:
        return
    detail = dict(method="noise_variance", matches=wave, views=obs, layer=layer)
    if (aligned(x, y, t, rate, detail, require=True)
            and abs(detail["broadband_delay"]["lag"])*1.e6 <= 50*rate):
        return t, detail


def _disputed(row, rate):
    """Two estimates must already disagree. Do not move an abrupt attack."""
    e = row.get("event") or {}
    if row.get("bass_body") or row.get("secondary_onsets") or any(
            row.get(k) or e.get(k)
            for k in ("locked", "manual", "close_pair", "clipped", "chirp_fit")):
        return False
    old = e.get("prior_frame")
    t = row.get("frame")
    if t is None or old is None or abs(t-old)*1.e6 <= 250*rate:
        return False
    if row["reason"] == "causal_edge":
        return not (e.get("prior") or {}).get("raw_agreement")
    return row["reason"] == "local_prediction" and bool(e.get("crossings"))


def refine(x, y, g, rate, offset, rows, raw, proposals):
    """Refine a ramp or a separately identified noisy note in the same cell."""
    out = list(proposals)
    index = {}
    for p in out:
        index.setdefault(p["slot"], []).append(p)
    for i, row in enumerate(rows):
        if raw[i].get("reason") != "noise" or row.get("frame") is None:
            continue
        event = row.get("event") or {}
        if row.get("bass_body") or row.get("secondary_onsets") or any(
                row.get(k) or event.get(k)
                for k in ("locked", "manual", "close_pair", "clipped", "chirp_fit")):
            continue
        origin = row["frame"]
        prior = index.get(i, [])
        if prior:
            entry = prior[0]
            if (len(prior) != 1 or entry["action"] != "additional"
                    or entry.get("source_method") != "noise"
                    or entry.get("timing_reference") != "original"):
                continue
            at = entry["frame"]
        elif _disputed(row, rate):
            at = origin
        else:
            continue
        measurement = _locate(x, y, at-offset, rate)
        if not measurement:
            continue
        t, detail = measurement
        if not _contained(t, i, g, rows, offset, rate, index):
            continue
        stamp = t+offset
        if not 250*rate < abs(stamp-at)*1.e6 <= 1000*rate:
            continue
        if prior:
            if abs(stamp-origin) < .003*rate:
                continue
        else:
            lo, hi = sorted((origin, event["prior_frame"]))
            if not lo-.000125*rate <= stamp <= hi+.000125*rate:
                continue
        trials = [at+p[0] for p in detail["views"]+[detail["layer"]]]
        proof = dict(slot=i, frame=stamp, validation=detail, trials=trials,
                     prior_frame=origin, timing_reference="original",
                     source_method="noise_variance", drum_method="noise_variance",
                     action="additional" if prior else "noise_variance",
                     spread_us=(max(trials)-min(trials))*1.e6/rate)
        if prior:
            proof["superseded"] = prior[0]
            out[out.index(prior[0])] = proof
        else:
            out.append(proof)
        index[i] = [proof]
    return out
