"""Align a measured soft kick to the same part of its repeating sweep."""
from copy import deepcopy

import numpy as np
from scipy.signal import sosfiltfilt

from .review_families import _mapmany
from .review_witness import _sos


def _matches(windows, rate):
    """Lag of each window relative to the first one, at three durations."""
    half = windows.shape[1] // 2
    reach = round(.0045 * rate)
    start = half - round(.003 * rate)
    peaks = []
    for duration in (.023, .047, .065):
        end = half + round(duration * rate)
        ref = windows[0, start:end]
        tests = windows[1:, start-reach:end+reach]
        peaks.append(_mapmany(tests, ref, reach, rate))
    return np.stack(peaks, axis=1)


def _agreement(raw, isolated, indices, rate, *, beats_per_bar=4):
    """Require support across bars, windows and both signals.

    Each peer is tested as a possible translation of the target, hence
    the sign flip. Select an actual measured lag nearest the group centre.
    """
    def good(m):
        return ((m[:, :, 1].min(axis=1) > .83)
                & (m[:, :, 2].min(axis=1) > .11)
                & (np.ptp(m[:, :, 0], axis=1) <= .00038 * rate))
    left = -np.median(raw[:, :, 0], axis=1)
    right = -np.median(isolated[:, :, 0], axis=1)
    valid = good(raw) & good(isolated) & (abs(left-right) <= .00030 * rate)
    ok = np.flatnonzero(valid)
    if len(ok) < max(8, .55 * len(indices)):
        return None
    centre = np.median(left[ok])
    near = ok[abs(left[ok]-centre) <= .0008 * rate]
    bars = {indices[k] //(4 * beats_per_bar) for k in near}
    if len(bars) < 3 or len(near) < max(8, .7 * len(ok)):
        return None
    if (abs(centre) > .003 * rate or
            abs(np.median(right[near])-centre) > .00030 * rate):
        return None
    k = min(near, key=lambda p: (abs(left[p]-centre), abs(left[p]-right[p]),
                                 -min(raw[p, :, 1]), indices[p]))
    shift = int(left[k])
    if abs(shift) > .003 * rate or abs(shift-centre) > .0002 * rate:
        return None
    return dict(shift=shift, peer=indices[k], peers=[indices[j] for j in near],
                raw=raw[k, :, :3].tolist(), isolated=isolated[k, :, :3].tolist())


def refine_sweep_phase(source, drums, observations, rate, *, drum_start=0, beats_per_bar=4):
    """Refine existing 'sweep' detections without adding hits or changing clicks.

    Use an immutable bank of nearby measured attacks, excluding the target
    bar. No tempo interpolation, grid-distance ranking or fabricated samples.
    Outputs refer to the untrimmed source. Only accepted sweeps are eligible.
    """
    if beats_per_bar not in (3, 4) or not isinstance(beats_per_bar, (int, np.integer)):
        raise ValueError("Expected 3 or 4 quarters per bar")
    if (not isinstance(rate, (int, np.integer)) or not 16000 <= rate <= 192000
            or not isinstance(drum_start, (int, np.integer)) or drum_start < 0
            or drum_start + len(drums) > len(source)
            or any(x.ndim != 2 or x.shape[1] != 2 or x.dtype.kind != 'f'
                   or not np.isfinite(x).all() for x in (source, drums))):
        raise ValueError("Invalid sample domain")
    result = deepcopy(observations)
    pad = round(.100 * rate)
    candidates = []
    for i, row in enumerate(result):
        if row["slot"] != i or (i and row["guide"] - result[i-1]["guide"] < .09 * rate):
            raise ValueError("Inconsistent event clock")
        event = row.get("event")
        if not event or event["method"] != "sweep" or "phase" in event:
            continue
        f = row["frame"]
        if (not isinstance(f, (int, np.integer)) or f != row["guide"] + event["offset"]
                or f < drum_start or f >= drum_start + len(drums)):
            raise ValueError("Inconsistent sweep position")
        if pad <= f - drum_start <= len(drums)-pad:
            candidates.append(i)
    if len(candidates) < 9:
        return result
    sos = _sos(rate, 35, 225)
    # Keep memory bounded on long tracks. All positions in this lookup
    # are the original observations, even if another row was just refined.
    from functools import lru_cache

    @lru_cache(maxsize=64)
    def patches(k):
        f = observations[k]["frame"]
        return tuple(sosfiltfilt(sos, x[f-a-pad:f-a+pad], axis=0)
                     for x, a in ((source, 0), (drums, drum_start)))

    for pos, i in enumerate(candidates):
        local = candidates[max(0, pos-44):pos+45]
        other = [k for k in local if k//(4 * beats_per_bar) != i//(4 * beats_per_bar) and k % 4 == i % 4]
        other = sorted(other, key=lambda k: (abs(k-i), k))[:28]
        if len(other) < 8 or len({k//(4 * beats_per_bar) for k in other}) < 3:
            continue
        hits = [_matches(np.stack(parts), rate)
                for parts in zip(*(patches(k) for k in [i, *other]))]
        proof = _agreement(*hits, other, rate, beats_per_bar=beats_per_bar)
        if proof is None:
            continue
        entry = result[i]
        delta = proof["shift"]
        f = entry["frame"] + delta
        if any(abs(f-result[n]["frame"]) < .060*rate for n in (i-1, i+1)
               if 0 <= n < len(result) and result[n].get("frame") is not None):
            continue
        proof["threshold_frame"] = entry["frame"]
        entry["frame"] = f
        entry["event"].update(offset=f-entry["guide"], phase=proof)
    return result
