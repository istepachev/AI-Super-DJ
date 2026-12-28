"""Cross-check sharp stereo edges against other bars of the same recording.

A sharp attack may occur inside a sustained sound, or next to a different
bass onset. Never overwrite the chosen pulse or use a click as a drum vote.
"""
from itertools import combinations
from numbers import Integral

import numpy as np
from scipy.signal import find_peaks

from .review_percussion import _check_inputs


def _peaks(source, ticks, rate, division):
    ms = rate/1000
    pre = round(4.5*ms)
    half = round(.55*ms)
    for i in range(division, len(ticks), 4):
        t = int(ticks[i])
        step = min(np.diff(ticks[max(0, i-1):i+2]))
        width = min(round(.40*step), round(42*ms))
        radius = width+pre+1
        if t < radius+1 or t+radius > len(source):
            continue
        lo = t-radius
        slope = np.diff(source[lo-1:t+radius].astype(float), axis=0)
        power = np.sum(slope*slope, axis=1)
        cs = np.r_[0., np.cumsum(power)]
        peaks = find_peaks(power, distance=half)[0]
        peaks = peaks[abs(peaks-radius) < width]
        past = (cs[peaks-half]-cs[peaks-pre])/(pre-half)
        fresh = (cs[peaks+half]-cs[peaks-half])/(2*half)
        ahead = (cs[peaks+pre]-cs[peaks+half])/(pre-half)
        strength = power[peaks]/np.maximum(past, 1.e-10)
        novelty = fresh/np.maximum(past, 1.e-10)
        clarity = power[peaks]/np.maximum(ahead, 1.e-10)
        ix = np.flatnonzero((strength >= 8) & (clarity >= 5) & (novelty >= 1.05)
                            & (power[peaks] > 1.e-9))
        score = np.log1p(strength)*np.log1p(novelty)*np.log1p(clarity)
        for k in ix[np.argsort(-score[ix], kind="stable")[:10]]:
            yield i, int(peaks[k]+lo), float(strength[k]), float(novelty[k])


def _peers(x, ticks, rate, peaks, meter):
    """Match signed differences over two durations. Require three other bars."""
    if len(peaks) < 4:
        return
    ms = rate/1000
    slots = np.array([p[0] for p in peaks])
    times = np.array([p[1] for p in peaks])
    bars = slots//(4*meter)
    phase = times-ticks[slots]

    def patches(a, b, delta=0):
        pos = times[:, None]+delta+np.arange(round(a*ms), round(b*ms))[None, :]
        buf = (x[pos].astype(float)-x[pos-1].astype(float)).reshape(len(times), -1)
        return buf/np.maximum(1.e-14, np.linalg.norm(buf, axis=1, keepdims=True))

    prior = patches(-1.35, -.30)
    early = patches(-.14, .33)
    late = patches(-.19, .73)
    links = [dict() for _ in peaks]
    # Compare nearby bars. Bound both candidate count and working arrays.
    for i in range(len(peaks)):
        ids = np.flatnonzero((bars > bars[i]) & (bars <= bars[i]+16)
                             & (abs(phase-phase[i]) < .8*ms))
        if not len(ids):
            continue
        keep = ids[abs(prior[ids]@prior[i]) < .32]
        if len(keep) > 96:  # Crowded, ambiguous subdivision
            continue
        for j in keep:
            links[i][int(j)] = None
    left = np.array([i for i, adj in enumerate(links) for j in adj], dtype=int)
    right = np.array([j for adj in links for j in adj], dtype=int)
    if not len(left):
        return
    links = [dict() for _ in peaks]
    best = np.zeros(len(left))
    shifts = np.zeros(len(left), int)
    for lag in range(-round(.10*ms), round(.10*ms)+1):
        a, b = patches(-.14, .33, lag), patches(-.19, .73, lag)
        back = patches(-1.35, -.30, lag)
        for k in range(0, len(left), 2048):
            part = slice(k, k+2048)
            u, v = left[part], right[part]
            e = np.einsum("ij,ij->i", early[u], a[v])
            f = np.einsum("ij,ij->i", late[u], b[v])
            score = (e+f)*.5
            past = np.einsum("ij,ij->i", prior[u], back[v])
            use = (score > best[part]) & (e > .72) & (f > .56) & (abs(past) < .32)
            best[part][use] = score[use]
            shifts[part][use] = lag
    for k in np.flatnonzero(best):
        i, j = int(left[k]), int(right[k])
        links[i][j] = int(shifts[k])
        links[j][i] = -int(shifts[k])
    for i, matches in enumerate(links):
        if len(matches) < 3:
            continue
        # The same sound must recur among the peers, even without this
        # bar. Two peers from a single bar supply only one reference.
        group = {}
        tolerance = max(1, round(.05*ms))
        for j in matches:
            mutual = {p for p in links[j].keys() & matches.keys()
                      if bars[p] != bars[j]
                      and abs(matches[j]+links[j][p]-matches[p]) <= tolerance}
            if not any(bars[p] != bars[q] and q in links[p]
                       and abs(matches[p]+links[p][q]-matches[q]) <= tolerance
                       for p, q in combinations(mutual, 2)):
                continue
            old = group.get(bars[j])
            if old is None or len(links[j]) > len(links[old]):
                group[bars[j]] = j
        if len(group) >= 3:
            yield i, [(j, matches[j]) for j in group.values()]


def _edge(x, at, peers, rate):
    """Time the observed leading slope, separately from its stronger maximum."""
    ms = rate/1000
    centre = round(2.5*ms)
    locs = np.array([at]+[p for p in peers])
    data = x[locs[:, None]+np.arange(-centre-1, round(.4*ms))]
    diff = np.diff(data.astype(float), axis=1)
    level = np.linalg.norm(diff, axis=2)
    height = level[:, centre]
    if min(height) < 1.e-6:
        return
    stack = diff[1:]/height[1:, None, None]
    # Estimate the common shape from other bars only, then require a
    # rising waveform on this bar in its own right.
    other = np.linalg.norm(np.median(stack, axis=0), axis=1)
    measured = []
    for env in (other, level[0]/height[0]):
        prior = env[:centre-round(.55*ms)]
        floor = np.median(prior)
        middle = env[centre]
        if middle < max(.45, 3.*floor):
            return
        for frac in (.14, .22):
            gate = max(frac*middle, floor*1.9)
            k = centre
            while k and env[k-1] > gate:
                k -= 1
            if centre-k > round(.42*ms):
                return
            measured.append(int(at+k-centre))
    if (max(measured)-min(measured))*1.e6 > 250*rate:
        return
    return measured


def sharp_positions(source, guides, rate, *, beats_per_bar=4):
    """Local source frames. A repeated stereo edge does not identify a drum."""
    ticks = _check_inputs(source, guides, rate, fast=True)
    if (not isinstance(beats_per_bar, Integral) or beats_per_bar not in (3, 4)
            or len(ticks) > 1024):
        raise ValueError("Invalid meter or excessive comparison interval")
    found = []
    for division in range(4):
        peaks = list(_peaks(source, ticks, rate, division))
        for index, peers in _peers(source, ticks, rate, peaks, beats_per_bar):
            slot, maximum, gain, rise = peaks[index]
            times = [peaks[k][1]+lag for k, lag in peers]
            stamps = _edge(source, maximum, times, rate)
            if stamps:
                found.append(dict(slot=slot, slope_peak=maximum, slope_start=stamps[-2],
                                  trials=stamps, strength=gain, rise=rise,
                                  peer_slots=[peaks[k][0] for k, _ in peers],
                                  peer_frames=times))
    return sorted(found, key=lambda event: (event["slot"], event["slope_start"]))


def inspect_sharp(source, guides, rate, *, origin=0, beats_per_bar=4):
    """Report only recurring edges that survive both search-clock shifts.

    All returned frames are absolute source positions. These are independent
    annotations, not downbeats, inferred strikes, or automatic alignment cues.
    """
    if not isinstance(origin, Integral) or isinstance(origin, bool) or origin < 0:
        raise ValueError("Invalid source origin")
    origin = int(origin)
    ticks = _check_inputs(source, guides, rate, fast=True)
    observed = sharp_positions(source, ticks, rate, beats_per_bar=beats_per_bar)
    shift = round(.010375*rate)
    if ticks[0] < shift or ticks[-1]+shift >= len(source):
        return dict(status="insufficient_margins", cells=[])
    if not observed:
        return dict(status="measured", cells=[])
    tests = []
    for delta in (-shift, shift):
        seen = sharp_positions(source, ticks+delta, rate, beats_per_bar=beats_per_bar)
        tests.append({(z["slot"], z["slope_peak"]): z for z in seen})
    cells = []
    for row in observed:
        i = row["slot"]
        key = i, row["slope_peak"]
        if not all(key in trial for trial in tests):
            continue
        peers = set(zip(row["peer_slots"], row["peer_frames"]))
        measurements = row["trials"].copy()
        for trial in tests:
            item = trial[key]
            peers.intersection_update(zip(item["peer_slots"], item["peer_frames"]))
            measurements.extend(item["trials"])
        spread = max(measurements)-min(measurements)
        if len(peers) < 3 or spread*1_000_000 > 250*rate:
            continue
        cells.append(dict(slot=i, bar=i//(4*beats_per_bar)+1,
                          beat=(i//4)%beats_per_bar+1, subdivision=i%4,
                          slope_start=origin+row["slope_start"], slope_peak=origin+row["slope_peak"],
                          guide=origin+int(ticks[i]), evidence="repeated_stereo_edge",
                          peer_slots=[q for q, _ in sorted(peers)],
                          peer_frames=[origin+v for _, v in sorted(peers)],
                          measurements=[origin+v for v in measurements],
                          spread_samples=spread))
    return dict(status="measured", cells=cells)
