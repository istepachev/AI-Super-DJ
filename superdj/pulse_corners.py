"""Distinguish two corners of a single tonal attack, using the original PCM.

Some short ramps have a sharper change of slope at the end of the ramp.
A tone fit alone can attach the pulse to that change or to an earlier
extrapolated zero. Look for both changes, without specifying a rise time.
Only refine a separately proven observation. Neither a high band transient
nor a weak separator signal by itself is evidence for an additional beat.
"""
from functools import lru_cache

import numpy as np
from scipy import fft
from scipy.signal import fftconvolve, firwin

from .pulse_delay import aligned
from .pulse_joint import _guard
from .pulse_side import _contained


@lru_cache(maxsize=24)
def _filters(rate, cutoff):
    half = round(.0017*rate)
    fir = firwin(half*2+1, cutoff, pass_zero=False, window=("kaiser", 9.))
    # Centre the difference. Its correlation peak is one sample before
    # the first sample on the rising slope. Remove this delay in _spikes.
    kernel = np.diff(fir, n=2, prepend=[0., 0.], append=[0., 0.])
    pulse = np.convolve(fir, fir)
    return fir, kernel/np.linalg.norm(kernel), pulse/pulse[2*half]


def _tone(z, at, rate):
    fresh = z[at:at+round(.013*rate)].astype(float)
    ref = z[at-round(.011*rate):at-round(.003*rate)].astype(float)
    cov = fresh.T@fresh/len(fresh)-ref.T@ref/len(ref)
    energy, axes = np.linalg.eigh(cov)
    if energy[-1] <= 1.e-7:
        return
    power = (abs(fft.rfft(fresh, n=rate//10, axis=0, workers=1))**2).sum(axis=1)
    peak = int(np.argmax(power))
    if not 3 <= peak <= 210:
        return
    purity = float(power[max(0, peak-12):peak+12].sum()/max(power.sum(), 1.e-10))
    if purity >= .72:
        return peak*10, axes[:, -1], purity


def _spikes(patch, rate, cutoff):
    fir, kernel, pulse = _filters(rate, cutoff)
    slope = fftconvolve(patch, kernel[:, None], mode="same", axes=0)
    corr = fftconvolve(slope, fir[:, None], mode="same", axes=0)
    half = len(patch)//2
    radius = round(rate*.0036)
    width = len(pulse)//2
    distance = abs(np.arange(len(patch))-half)
    background = (distance > radius+round(.0015*rate)) & (distance < half-width)
    floor = max(float(np.median(np.sum(corr[background]**2, axis=1))), 1.e-15)
    trials = []
    for _ in range(4):
        active = corr[half-radius:half+radius]
        k = int(np.argmax(np.sum(active*active, axis=1)))+half-radius
        uv = corr[k].copy()
        energy = float(uv@uv)
        strength = float(10*np.log10(max(1.e-20, energy)/floor))
        trials.append((k-half+1, strength, uv/max(energy**.5, 1.e-14)))
        # Do not mistake lobes of the first correlation for the next event.
        corr[k-width:k+width+1] -= pulse[:, None]*uv
    return trials


def _pair(patch, rate, axes, cutoff, *, primary=False):
    peaks = _spikes(patch, rate, cutoff)
    levels = [v for _, v, _ in peaks[:2]]
    if (min(levels) < (16 if primary else 12) or max(levels) < (18 if primary else 15)
            or min(levels)-max(v for _, v, _ in peaks[2:]) < (3 if primary else 1.5)):
        return
    projections = [float(abs(u@axis)) for _, _, u in peaks[:2] for axis in axes]
    if min(projections) < .95:
        return
    t, end = sorted(t for t, _, _ in peaks[:2])
    if not .00020*rate <= end-t <= .0032*rate or abs(t) > .00125*rate:
        return
    return dict(cutoff_nyquist=cutoff, start=t, end=end, levels_db=levels,
                min_projection=min(projections))


def _locate(x, y, at, rate):
    width = round(.0205*rate)
    if at < width or at+width > min(len(x), len(y)) or not 32000 <= rate <= 96000:
        return
    left = _tone(x, at, rate)
    if not left:
        return
    right = _tone(y, at, rate)
    if not right or abs(left[0]-right[0]) > max(25, .20*left[0]):
        return
    patch = x[at-width:at+width].astype(float)
    axes = left[1], right[1]
    direct = _pair(patch, rate, axes, .875, primary=True)
    if not direct:
        return
    for cutoff in (.91, .825):
        alternate = _pair(patch, rate, axes, cutoff)
        if not alternate or any(abs(direct[k]-alternate[k])*1.e6 > 75*rate
                                for k in ("start", "end")):
            continue
        t = at+direct["start"]
        matches = _guard(x, y, t, rate)
        if not matches:
            return
        detail = dict(method="slope_pair", matches=matches, pairs=[direct, alternate],
                      frequency_hz=[left[0], right[0]], purity=[left[2], right[2]])
        if (aligned(x, y, t, rate, detail, require=True)
                and abs(detail["broadband_delay"]["lag"])*1.e6 <= 50*rate):
            return t, detail


def refine(x, y, g, rate, offset, rows, proposals):
    """Preserve direct sample labels, manual edits and unrelated instruments."""
    index = {}
    for p in proposals:
        index.setdefault(p["slot"], []).append(p)
    out = list(proposals)
    for k, p in enumerate(proposals):
        if (p.get("source_method") not in ("spectrum", "difference", "impulse")
                or p.get("timing_reference") != "original"
                or p.get("validation", {}).get("method") != "waveform"):
            continue
        i = p["slot"]
        row = rows[i]
        event = row.get("event") or {}
        if p.get("action") not in ("new", "refinement", "additional") or row.get("bass_body"):
            continue
        if any(row.get(flag) or event.get(flag)
                for flag in ("manual", "locked", "clipped", "close_pair", "chirp_fit")):
            continue
        at = p["frame"]-offset
        result = _locate(x, y, at, rate)
        if not result:
            continue
        t, detail = result
        if abs(t-at)*1.e6 <= 125*rate:
            continue
        neighbours = [q["frame"] for q in index[i] if q is not p]
        if p["action"] == "additional" and row.get("frame") is not None:
            neighbours.append(row["frame"])
        if (not _contained(t, i, g, rows, offset, rate, index)
                or any(abs(t+offset-u) <= .003*rate for u in neighbours)):
            continue
        trials = [p["frame"]+q["start"] for q in detail["pairs"]]
        out[k] = dict(p, frame=t+offset, source_method="slope_pair", validation=detail,
                      trials=trials, spread_us=(max(trials)-min(trials))*1.e6/rate,
                      superseded=p)
        index[i] = [out[k] if other is p else other for other in index[i]]
    return out


def _isolated(x, y, at, rate):
    """For a short rise demand one dominant change of slope in three bands."""
    half = round(.0205*rate)
    if at < half or at+half > min(len(x), len(y)) or not 32000 <= rate <= 96000:
        return
    a, b = _tone(x, at, rate), _tone(y, at, rate)
    if not a or not b or abs(a[0]-b[0]) > max(25, .20*a[0]):
        return
    patch = x[at-half:at+half].astype(float)
    obs = []
    for cutoff, level, margin in ((.875, 24., 10.), (.91, 24., 10.), (.825, 14., 3.)):
        peaks = _spikes(patch, rate, cutoff)
        step, power, axis = peaks[0]
        gap = power-max(v for _, v, _ in peaks[1:])
        if (power < level or gap < margin or abs(step) > .001*rate
                or min(abs(a[1]@axis), abs(b[1]@axis)) < .95):
            return
        obs.append(dict(cutoff_nyquist=cutoff, start=step, power_db=power, margin_db=gap))
    shifts = [p["start"] for p in obs]
    if (max(shifts)-min(shifts))*1.e6 > 100*rate:
        return
    t = at+sorted(shifts)[1]
    matches = _guard(x, y, t, rate)
    if not matches:
        return
    proof = dict(method="slope_change", matches=matches, views=obs,
                 frequency_hz=[a[0], b[0]], purity=[a[2], b[2]])
    if (aligned(x, y, t, rate, proof, require=True)
            and abs(proof["broadband_delay"]["lag"])*1.e6 <= 50*rate):
        return t, proof


def refine_short(x, y, g, rate, offset, rows, raw, proposals):
    """Refine a short tonal edge or retain an earlier, distinct causal hit."""
    index = {}
    out = list(proposals)
    for p in proposals:
        index.setdefault(p["slot"], []).append(p)
    for i, row in enumerate(rows):
        if raw[i].get("reason") != "spectrum" or row.get("frame") is None:
            continue
        ev = row.get("event") or {}
        if row.get("bass_body") or row.get("secondary_onsets") or any(
                row.get(k) or ev.get(k)
                for k in ("locked", "manual", "close_pair", "clipped", "chirp_fit")):
            continue
        info = raw[i].get("evidence") or {}
        delta = info.get("difference") or {}
        fit = info.get("stereo") or {}
        if (delta.get("rise_ms", 10.) > 1. or fit.get("rise_ms", 10.) > 1.25
                or max(delta.get("sensitivity_us", 1.e6), fit.get("sensitivity_us", 1.e6)) > 75.
                or abs(delta["frame"]-fit["frame"])*1.e6 > 125*rate):
            continue
        prior = index.get(i, [])
        at = raw[i]["frame"]
        if prior:
            entry = prior[0]
            if (len(prior) != 1 or entry["action"] != "refinement"
                    or entry.get("source_method") != "spectrum"
                    or entry.get("timing_reference") != "original"
                    or entry["frame"] != at+offset):
                continue
        elif row["reason"] != "causal_edge" or at+offset-row["frame"] < .001*rate:
            continue
        result = _isolated(x, y, at, rate)
        if not result:
            continue
        t, detail = result
        if not _contained(t, i, g, rows, offset, rate, index):
            continue
        if prior:
            if abs(t-at)*1.e6 <= 125*rate:
                continue
        elif not .0015*rate <= t+offset-row["frame"] <= .003*rate:
            continue
        trials = [at+offset+v["start"] for v in detail["views"]]
        proof = dict(slot=i, frame=t+offset, validation=detail, trials=trials,
                     prior_frame=row["frame"], timing_reference="original",
                     source_method="slope_change", drum_method="waveform",
                     action="refinement" if prior else "additional",
                     spread_us=(max(trials)-min(trials))*1.e6/rate)
        if prior:
            proof["superseded"] = prior[0]
            out[out.index(prior[0])] = proof
        else:
            out.append(proof)
        index[i] = [proof]
    return out
