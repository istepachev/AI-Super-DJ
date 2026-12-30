"""An independent audition locator for a multi-instrument cell.

The clock, primary event, paired secondary onset and recommended first
listen all stay intact. This module has no vote in a beat consensus.
Remeasuring a different instrument on the stereo master does not establish
a drum in the source or authorise a warp.
"""
from __future__ import annotations

from numbers import Integral

import numpy as np
from scipy.signal import find_peaks

from .attack_arbitration import new_noise_edge
from .attack_bass import bass_slope
from .attack_ramp import _kernel, slope_pair
from .attack_sweep import _pitch_observations, _whiten, bass_sweep
from .attack_tonal import _peaks, tonal_rise
from .pulse_candidates import _direct
from .pulse_spectral import difference_fit


def _corner(x, t, rate, order, span_ms):
    width, radius = round(span_ms*rate/1000), round(.0045*rate)
    if t < width or t+width > len(x):
        return
    y = np.diff(x[t-width:t+width].astype(float), n=order, axis=0)
    z = np.column_stack([np.correlate(col, _kernel(order), "valid") for col in y.T])
    origin = width-order+1
    bg = np.vstack((z[:origin-radius], z[origin+radius:]))
    ray = _whiten(bg)
    power = np.linalg.norm(z@ray, axis=1)
    peaks = find_peaks(power, distance=max(1, round(.00016*rate)))[0]
    peaks = peaks[np.abs(peaks-origin) < radius]
    if len(peaks) < 3:
        return
    top = peaks[np.argsort(-power[peaks])[:3]]
    k = int(top[0])
    strength = float(power[k])
    base = np.percentile(np.linalg.norm(bg@ray, axis=1), 99.9)
    contrast = float(strength/max(1.e-12, base))
    dominance = float(strength/max(1.e-12, power[top[1]]))
    gap = float(strength/max(1.e-12, power[top[2]]))
    if strength < 6 or contrast < 1.1 or dominance < 1.28 or gap < 1.5:
        return
    return dict(order=order, span_ms=span_ms, frame=t+k-origin+1, strength=strength,
                contrast=contrast, dominance=dominance, gap=gap,
                axis=(z[k]/np.linalg.norm(z[k])).tolist())


def _local_bass(x, t, rate):
    """A distinct slope, a falling bass pitch and three free waveform fits."""
    views = []
    scale = min(1., (rate/48000)**2, 96000/rate)
    for half_order, width in ((14, 32), (20, 30), (27, 28)):
        view = _corner(x, t, rate, 2*round(half_order*scale), width)
        if not view:
            return
        views.append(view)
    if len({v["order"] for v in views}) != 3:
        return
    stamps = sorted(v["frame"] for v in views)
    if (stamps[2]-stamps[0] > 1 or
            min(abs(np.dot(v["axis"], views[0]["axis"])) for v in views) < .97):
        return
    m = stamps[1]
    if abs(m-t)*4000 <= rate or abs(m-t) > .0035*rate:
        return
    body = _pitch_observations(x, m, rate, np.asarray(views[0]["axis"]))
    if (not body or body[0]["hz"]-body[-1]["hz"] < 15 or
            any(b["share"] < .75 or b["growth"] < 4 or
                b["direction"] < .95 or b["purity"] < .9 for b in body)):
        return
    step = round(.0005*rate)
    fits = [difference_fit(x, m+delta, rate, body[1]["hz"]) for delta in (-step, 0, step)]
    if not all(fits):
        return
    times = [v["frame"] for v in fits]
    if ((max(times)-min(times))*1_000_000 > 85*rate or
            (max(stamps+times)-min(stamps+times))*8000 > rate or
            any(v["sensitivity_us"] > 75 or v["residual"] > .065 for v in fits) or
            np.ptp([v["rise_ms"] for v in fits]) > .15):
        return
    return dict(method="bass_corner", frame=m, views=views, body=body, fits=fits,
                trials=[m, stamps[0], stamps[2], *times])


def _noise_view(x, t, rate, lag):
    """Marginalise over the attack time and duration of a rising noise source."""
    h = round(.018*rate)
    if t < h or t+h > len(x):
        return
    raw = x[t-h:t+h].astype(float)
    if lag == 0:
        innovation = np.diff(raw, n=3, axis=0)
        centre = h-3
    else:
        frames = np.lib.stride_tricks.sliding_window_view(raw, lag+1, axis=0)
        train = frames[:h-lag-round(rate*.002)]
        past = train[:, :, :-1].reshape(len(train), -1)
        gram = past.T@past
        if not np.trace(gram) > 1.e-12:
            return
        penalty = np.eye(len(gram))*(np.trace(gram)/len(gram)*.0001)
        model = np.linalg.solve(gram+penalty, past.T@train[:, :, -1])
        innovation = frames[:, :, -1]-frames[:, :, :-1].reshape(len(frames), -1)@model
        centre = h-lag
    pre = innovation[centre-round(.008*rate):centre-round(.002*rate)]
    post = innovation[centre+round(.0017*rate):centre+round(.006*rate)]
    beam = _whiten(pre)
    y = post@beam
    power, directions = np.linalg.eigh(y.T@y/len(y))
    strength = float(power[-1])
    if not 15 <= strength <= 1.e8 or power[0] > 2.5:
        return
    z = innovation@(beam@directions[:, -1])
    half, radius = round(rate*.0036), round(rate*.0025)
    energy = np.minimum(z[centre-half:centre+half]**2, 10*strength)
    offsets = np.arange(radius, -radius-1, -1)
    timeline = np.arange(-half-radius, half+radius)+1
    bank = []
    # Number each likelihood by the change point in the original sample
    # clock. Estimate a duration instead of assuming a fixed-envelope hit.
    for us in range(100, 2900, 50):
        ramp = np.clip(timeline/(rate*us/1.e6), 0., 1.)
        variance = 1.+(strength-1)*ramp**2
        total = np.cumsum(np.r_[0., np.log(variance)])
        cost = total[len(energy):]-total[:-len(energy)]
        bank.append(cost+np.correlate(1./variance, energy, "valid"))
    bank = np.stack(bank)
    weights = np.exp(.5*(bank.min()-bank)).sum(0)
    weights /= weights.sum()
    mean = float(weights@offsets)
    sigma = float(np.sqrt(weights@(offsets-mean)**2))
    if sigma*5000 > rate or abs(mean) > .002*rate:
        return
    return dict(lag=lag, frame=t+round(mean), sigma_samples=sigma, strength=strength)


def _ringing_noise(x, t, rate, prior):
    # A pure narrow-band sound and a later unrelated edit are a frequent
    # false positive. Require a *new* early partial on the noisy transient.
    radius = round(.010*rate)
    if any(v["share"] > .4 for v in _peaks(x, prior, radius, rate)):
        return
    peaks = _peaks(x, t, radius, rate)
    if (not peaks or peaks[0]["share"] < .15 or
            abs(peaks[0]["start"]-t) > .006*rate):
        return
    views = [_noise_view(x, t, rate, lag) for lag in (0, 2, 3)]
    if not all(views):
        return
    frames = sorted(v["frame"] for v in views)
    if (frames[2]-frames[0])*8000 > rate:
        return
    if not all(new_noise_edge(x, n, rate) for n in set(frames)):
        return
    return dict(method="ringing_noise", frame=frames[1], views=views, peak=peaks[0],
                trials=[frames[1], frames[0], frames[2]])


def _batch(x, guide, radius, rate, prior, raw, source_method):
    step = round(.0005*rate)
    candidates = []
    for dt in (0, -step, step):
        trials = [
            tonal_rise(x, guide+dt, radius, rate, prior),
            bass_slope(x, prior+dt, rate, prior),
            slope_pair(x, prior+dt, rate, prior),
            bass_sweep(x, guide+dt, radius, rate, prior),
            _local_bass(x, prior+dt, rate),
        ]
        if source_method == "noise" and raw-prior > .012*rate:
            trials.append(_ringing_noise(x, raw+dt, rate, prior))
        candidates.append({v["method"]: v for v in trials if v})
        if not candidates[-1]:
            return
    return candidates


def _consensus(groups, rate, prior, valid):
    if not groups or len(groups) != 3:
        return
    consistent = sorted(set.intersection(*(set(g) for g in groups)))
    if not consistent:
        return
    # Even a method seen just once can veto an incompatible answer.
    stamps = []
    for name in sorted(set.union(*(set(g) for g in groups))):
        records = [g[name] for g in groups if name in g]
        if any(len(r["trials"]) < 2 or r["trials"][0] != r["frame"] for r in records):
            return
        stamps.extend(t for record in records for t in record["trials"])
        if name in ("bass_sweep", "slope_pair"):
            ends = [v["end"] if name == "slope_pair" else v["frame"]+v["length"]
                    for r in records for v in r["views"]]
            if ((max(ends)-min(ends))*8000 > rate or not all(map(valid, ends))):
                return
        if name in ("tonal_rise", "ringing_noise"):
            centres = [r["peak"]["centre"] for r in records]
            if max(centres)-min(centres) > 55:
                return
    if ((max(stamps)-min(stamps))*4000 > rate or not all(map(valid, stamps))
            or min(abs(t-prior) for t in stamps)*4000 <= rate):
        return
    # One central estimate per agreeing method. More analysis filters
    # cannot give one instrument more votes. Never choose by grid distance.
    times = sorted(groups[0][name]["frame"] for name in consistent)
    return dict(frame=times[(len(times)-1)//2], methods=consistent,
                trials=stamps, views=groups, advisory_only=True)


def secondary_review(x, guide, width, row, prior, rate):
    """Offer a listening position only after corroboration of the earlier choice."""
    raw, options = row.get("frame"), row.get("secondary_onsets")
    if (row.get("reason") not in ("multiband", "outer_transient") or
            not options or len(options) != 1 or raw == prior):
        return
    companion = options[0]
    for v in (row, row.get("event") or {}, companion):
        if any(v.get(k) for k in ("bass_body", "manual", "locked", "close_pair",
                                  "clipped", "chirp_fit")):
            return

    def valid(t):
        return (isinstance(t, Integral) and not isinstance(t, bool) and
                0 <= t < len(x) and 2*abs(int(t)-guide) < width)

    if (not valid(raw) or not valid(prior) or companion.get("drum_method") != "waveform"
            or _direct(companion, row["slot"], raw, rate) != prior
            or not all(map(valid, companion["trials"]))):
        return
    radius = min(round(.065*rate), (width-1)//2)
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            groups = _batch(x, guide, radius, rate, int(prior), int(raw), companion["source_method"])
            return _consensus(groups, rate, prior, valid)
    except (np.linalg.LinAlgError, FloatingPointError):
        return None
