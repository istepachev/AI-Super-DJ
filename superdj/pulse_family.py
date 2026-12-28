"""Identify recurring kick waveforms when a single decaying chirp fails.

This is a relative phase measurement. A matched bass tail is not a new
attack. Record the actual delays, including disagreements and holes, without
moving an observation, copying a beat period, or inventing a leading edge.
"""
from numbers import Integral

import numpy as np
from scipy.signal import butter, fftconvolve, sosfiltfilt


def _lag(tape, template, reach, exclusion):
    """Normalized correlation, including the strongest distant competitor."""
    n = len(template)
    norm = np.r_[0., np.cumsum(tape*tape)]
    energy = np.maximum(0., norm[n:]-norm[:-n])
    num = fftconvolve(tape, template[::-1], mode="valid")
    score = num / np.sqrt(np.maximum(1.e-20, (template@template)*energy))
    top = int(np.argmax(score))
    if not 0 < top < 2*reach or energy[top] < n*1.e-9:
        return None
    rival = max(score[:max(0, top-exclusion)].max(initial=-1.),
                score[top+exclusion+1:].max(initial=-1.))
    return top-reach, float(score[top]), float(score[top]-rival)


def _rise(q, k, rate):
    """Require a substantial attack, then a changing pitch in the bass."""
    def power(left, right):
        z = q[k+round(rate*left):k+round(rate*right)]
        return float(z@z)/len(z)
    before = power(-.040, -.006)
    onset = power(.002, .025)
    body = power(.025, .095)
    if onset < max(4.e-7, 3.5*before) or body < max(1.e-7, 1.7*before):
        return False
    # Positive and negative half waves, one period per pair of crossings.
    seg = q[k:k+round(rate*.139)]
    turns = np.flatnonzero(np.diff(seg > 0))
    hz = rate/(turns[2:]-turns[:-2])
    early = hz[turns[1:-1] < .052*rate]
    late = hz[turns[1:-1] > .077*rate]
    if min(len(early), len(late)) < 2:
        return False
    high, low = np.median(early), np.median(late)
    return 24 <= low <= 130 and 1.13*low < high <= 270


def _patches(audio, centres, pad, rate, axis, band):
    sos = butter(4, band, btype="bandpass", fs=rate, output="sos")
    out = np.empty((len(centres), 2*pad), dtype=float)
    for i, t in enumerate(centres):
        out[i] = audio[t-pad:t+pad]@axis
    return sosfiltfilt(sos, out, axis=-1)


def _axis(y, t, rate):
    # Keep cancellation-resistant stereo information without flipping
    # polarity independently in each cell.
    s = y[t:t+round(.100*rate)].astype(float)
    return np.linalg.eigh(s.T@s)[1][:, -1]


def _initial(bank, seed, shift, pad, reach, rate):
    start, stop = pad-round(.005*rate), pad+round(.145*rate)
    ref = bank[seed, start+shift:stop+shift]
    peers = {}
    for j, q in enumerate(bank):
        hit = _lag(q[start-reach:stop+reach], ref, reach, round(.006*rate))
        if (hit is not None and hit[1] >= .90 and hit[2] >= .12 and
                _rise(q, pad+hit[0], rate)):
            peers[j] = hit[0]
    return peers


def _check(bank, source, peers, j, pad, reach, rate, *, tone=None, cutoff=None):
    """Leave the examined waveform out of its own median reference."""
    refs = []
    left, right = pad-round(.005*rate), pad+round(.182*rate)
    for i, shift in peers.items():
        if i != j:
            patch = bank[i, left+shift:right+shift]
            refs.append(patch/max(1.e-10, np.linalg.norm(patch)))
    median = np.median(np.stack(refs), axis=0)
    out = []
    for q in (bank[j], source[j]):
        hits = []
        for lo, hi in ((-.005, .145), (.024, .182), (.034, .120)):
            start, stop = pad+round(lo*rate), pad+round(hi*rate)
            args = (q[start-reach:stop+reach], median[start-left:stop-left],
                    reach, round(.006*rate))
            if tone is None:
                hit = _lag(*args)
            else:
                from .pulse_carrier import projected_lag
                hit = projected_lag(*args, tone, rate, 2*tone < cutoff+14)
            if hit is None or hit[1] < .80 or hit[2] < .12:
                return None
            hits.append(hit)
        out.append(dict(lags=[v[0] for v in hits],
                        correlation=round(min(v[1] for v in hits), 6),
                        margin=round(min(v[2] for v in hits), 6)))
    return out


def _agreement(proof, rate):
    by_signal = [[v[i] for v in proof] for i in range(2)]
    lags = np.array([[h["lags"] for h in layers] for layers in by_signal])
    centres = np.rint(np.median(lags, axis=(1, 2))).astype(int)
    # Each window length is checked separately, including the shortest
    # tail. Never average away a disagreement between the two recordings.
    spread = np.ptp(lags, axis=2)
    diff = np.abs(lags[1]-lags[0])
    bands = np.abs(np.median(lags[:, 0],axis=1)-np.median(lags[:, 1],axis=1))
    stable = np.max(spread)*1e6 <= 250*rate and np.max(bands)*1e6 <= 250*rate
    agreement = np.max(diff)*1e6 <= 250*rate
    status = "relative" if stable and agreement else "competing" if stable else "unstable"
    return dict(status=status, source_offset=int(centres[1]), layer_offset=int(centres[0]),
                worst_delay_us=round(float(diff.max())*1e6/rate, 3),
                worst_spread_us=round(float(max(spread.max(), bands.max()))*1e6/rate, 3),
                windows=proof)

def _origin(row):
    if row.get("event") and row["event"].get("method") not in (
            "stereo_repeat", "repeated", "family", "predicted"):
        return row.get("frame"), True
    b = row.get("bass_body")
    if b and b.get("corroborated"):
        return b["region"], False
    return None, False


def _groups(x, y, rows, ids, rate, meter, pad, reach, origin):
    ticks = np.array([int(rows[i]["guide"]) for i in ids])
    bar = 4*meter
    seeds = []
    for j, i in enumerate(ids):
        at, observed = _origin(rows[i])
        if at is not None and abs(at-ticks[j]) < reach:
            seeds.append((not observed, j, int(at)-int(ticks[j])))
    used = set()
    for estimate, seed, shift in sorted(seeds):
        if seed in used:
            continue
        axis = _axis(y, ticks[seed]+shift-origin, rate)
        example = _patches(y, [ticks[seed]-origin], pad, rate, axis, (24,300))
        if not _rise(example[0], pad+shift, rate):
            continue
        bank = _patches(y, ticks-origin, pad, rate, axis, (24,300))
        peers = _initial(bank, seed, shift, pad, reach, rate)
        if seed not in peers or len(peers) < 4 or len({ids[k]//bar for k in peers}) < 3:
            continue
        used.update(peers)
        proofs = {j: [] for j in peers}
        views = []
        for band in ((19,93), (22,160)):
            layer = _patches(y, ticks-origin, pad, rate, axis, band)
            original = _patches(x, ticks, pad, rate, axis, band)
            views.append((layer, original, band[1]))
            for j in peers:
                check = _check(layer, original, peers, j, pad, reach, rate)
                if check:
                    proofs[j].append(check)
        positions = []
        for j in peers:
            i = ids[j]
            item = dict(slot=i, guide=int(ticks[j]), coarse_offset=peers[j])
            if len(proofs[j]) == 2:
                item.update(_agreement(proofs[j], rate))
                if (item["status"] != "relative" and item["worst_delay_us"] <= 1500
                        and item["worst_spread_us"] <= 1500):
                    from .pulse_carrier import adjacent_tone
                    hz = adjacent_tone(x, axis, int(ticks[j])+peers[j], rate)
                    if hz is not None:
                        checks = [_check(u, v, peers, j, pad, reach, rate, tone=hz, cutoff=f)
                                  for u, v, f in views]
                        if all(checks):
                            fit = _agreement(checks, rate)
                            item["carrier_hz"] = hz
                            item["projected"] = fit
                            if (fit["status"] == "relative"
                                    and abs(fit["layer_offset"]-item["layer_offset"])*1e6 <= 250*rate
                                    and min(t["correlation"] for l in checks for t in l) >= .9):
                                item["raw"] = {k: item[k] for k in fit}
                                item.update(fit)
                                item.pop("projected")
                if abs(item["layer_offset"]-peers[j])*1e6 > 250*rate:
                    item["status"] = "unstable"
                item["source_frame"] = int(ticks[j])+item["source_offset"]
                item["layer_frame"] = int(ticks[j])+item["layer_offset"]
            else:
                item["status"] = "unconfirmed"
            positions.append(item)
        refs = []
        for item in positions:
            i = item["slot"]
            at, known = _origin(rows[i])
            if (known and item["status"] == "relative"
                    and abs(at-item["source_frame"])*1e6 <= 250*rate
                    and abs(at-item["layer_frame"])*1e6 <= 250*rate):
                refs.append(i)
        yield dict(seed_slot=ids[seed], seed_frame=int(ticks[seed])+shift,
                   drift=_drift(positions, rate, meter),
                   seed_is_region=estimate, references=refs, positions=positions,
                   reference_bars=len({i//bar for i in refs}))


def trace_bass_families(source, drums, rows, rate, *, drum_start=0, beats_per_bar=4):
    """Report recurring bass pulses with strictly relative timing.

    Offsets use the original sample rate and source origin, including when
    the isolated track is shorter. Per-phase comparisons never cross from
    a downbeat to a subdivision. No sample is generated or replaced.
    """
    from .review_percussion import _check_inputs
    if (not isinstance(drum_start, Integral) or drum_start < 0 or
            drum_start+len(drums) > len(source) or not isinstance(beats_per_bar, Integral)
            or beats_per_bar not in (3, 4)):
        raise ValueError("Invalid layer or meter")
    g = _check_inputs(source, [p["guide"] for p in rows], rate, fast=True)
    _check_inputs(drums, g-drum_start, rate, fast=True)
    bar = int(4*beats_per_bar)
    reach = min(round(.052*rate), (int(min(np.diff(g)))-1)//2)
    pad = round(.246*rate)
    valid = set()
    for i, row in enumerate(rows):
        if row["slot"] != i or (row.get("event") and
                row.get("frame") != int(g[i])+row["event"]["offset"]):
            raise ValueError("Inconsistent hit")
        if (row.get("clipped") or row.get("locked") or row.get("manual")
                or not pad <= g[i]-drum_start <= len(drums)-pad):
            continue
        valid.add(i)
    families = []
    for first in range(0, len(rows), 8*bar):
        for phase in range(4):
            ids = [i for i in range(first+phase, min(first+8*bar,len(rows)), 4) if i in valid]
            if len(ids) >= 4:
                families.extend(_groups(source, drums, rows, ids, rate, beats_per_bar,
                                        pad, reach, int(drum_start)))
    return dict(families=families, scope="Relative phase only. Never count as a new onset.")


def _drift(positions, rate, meter):
    """Report only a period supported by previously withheld complete bars."""
    hits = [v for v in positions if v["status"] == "relative"]
    if len(hits) < 4:
        return None
    beat = np.array([v["slot"]//4 for v in hits])
    bars = beat//meter
    frames = np.array([v["source_frame"] for v in hits], dtype=np.float64)
    offsets = np.array([v["source_offset"] for v in hits])
    result = dict(division=hits[0]["slot"]%4, first=hits[0]["slot"], last=hits[-1]["slot"],
                  matches=len(hits), delta_us=round(int(offsets[-1]-offsets[0])*1e6/rate, 3),
                  span_us=round(int(np.ptp(offsets))*1e6/rate, 3),
                  period_samples=None, check_clock=False)
    if len(np.unique(bars)) < 3 or len(hits) < 2*meter:
        return result
    errors = []
    for bar in np.unique(bars):
        train = bars != bar
        fit = np.polyfit(beat[train], frames[train], 1)
        errors.extend(np.abs(frames[~train]-np.polyval(fit, beat[~train])))
    result["held_bar_worst_us"] = round(float(max(errors))*1e6/rate, 3)
    if max(errors)*1e6 > 750*rate:
        return result
    step = float(np.polyfit(beat, frames, 1)[0])
    result.update(period_samples=step, bpm=60*rate/step,
                  check_clock=abs(result["delta_us"]) > 3000)
    return result
