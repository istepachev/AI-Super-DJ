"""Measure spacing of repeated audio independently of any selected attack.

This test uses two-way normalized stereo waveform comparisons. The input
clock proposes pairs of bars only. No detected interval can populate a
missing attack, determine absolute phase or authorize a tempo change.
"""
from fractions import Fraction
from statistics import median

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft

from .pulse_companions import _integer


def _lags(reference, target, span, reach, rate, centres=None):
    """One template per recording, no wrapping or prescribed lag."""
    centre = reference.shape[1]//2
    if centres is None:
        x = reference[:, centre-span:centre+span]
    else:
        at = np.arange(len(reference))[:, None]
        positions = centre+centres[:, None]+np.arange(-span, span)
        x = reference[at, positions]
    y = target[:, centre-span-reach:centre+span+reach]
    width = x.shape[1]
    n = next_fast_len(y.shape[1]+width-1)
    cross = (rfft(y, n, axis=1)*rfft(x[:, ::-1], n, axis=1)).sum(axis=2)
    dots = irfft(cross, n, axis=1)[:, width-1:width+2*reach]
    energy = np.cumsum(np.sum(y*y, axis=2), axis=1)
    energy = np.column_stack((np.zeros(len(energy)), energy))
    power = energy[:, width:]-energy[:, :-width]
    level = np.sum(x*x, axis=(1, 2))
    similarity = dots/np.sqrt(np.maximum(level[:, None]*power, 1.e-20))
    at = similarity.argmax(axis=1)
    best = similarity[np.arange(len(at)), at]
    rivals = np.abs(np.arange(similarity.shape[1])-at[:, None]) > round(.001*rate)
    margin = best-np.max(np.where(rivals, similarity, -1), axis=1)
    baseline = np.median(similarity, axis=1)
    scale = np.median(np.abs(similarity-baseline[:, None]), axis=1)
    z = (best-baseline)/np.maximum(scale*1.4826, 1.e-5)
    active = np.minimum(level, power[np.arange(len(at)), at]) > 1.e-10*width
    return np.column_stack((at-reach, best, margin, z, active))


def _measure(x, pairs, ticks, rate, reach):
    length = round(.110*rate)
    radius = length+reach
    indices = np.arange(-radius-1, radius)
    width = max(1, round(12*48000/rate))
    for k in range(0, len(pairs), width):
        subset = pairs[k:k+width]
        i, j = np.asarray(subset).T
        left = np.diff(x[ticks[i, None]+indices].astype(float), axis=1)
        right = np.diff(x[ticks[j, None]+indices].astype(float), axis=1)
        trials = []
        for span in (round(.070*rate), length):
            direct = _lags(left, right, span, reach, rate)
            # Move the return template onto the physical audio selected by
            # the first search. Otherwise a 17 ms slip can clip an unrelated
            # loud neighbour into only one side of the comparison. The
            # return search still spans the entire original uncertainty.
            shifts = direct[:, 0].astype(int)
            reverse = _lags(right, left, span, reach, rate, centres=shifts)
            reverse[:, 0] = shifts-reverse[:, 0]
            trials.extend((direct, reverse))
        estimates = np.stack(trials, axis=1)
        for (u, v), obs in zip(subset, estimates):
            lags = obs[:, 0].astype(int).tolist()
            score, margin, z, active = obs[:, 1:].min(axis=0)
            if (not active or score < .48 or margin < .07 or z < 5
                    or max(abs(t) for t in lags) >= reach
                    or (max(lags)-min(lags))*1_000_000 > 250*rate):
                continue
            yield dict(first=u, second=v, guide_gap=int(ticks[v]-ticks[u]),
                       lags=lags, score=float(score), margin=float(margin), z=float(z))


def _summary(links, rate, meter):
    # Split by bar, never by note within one bar. Exclude all cross-fold
    # comparisons for fitting. One median vote per pair of source bars.
    by_bar = {}
    for link in links:
        i, j = link["first"]//meter, link["second"]//meter
        if i % 2 == j % 2:
            by_bar.setdefault((i, j), []).append(link)
    fits = []
    for fold in (0, 1):
        examples = [(a, b) for a, b in by_bar if a % 2 == fold]
        if len(examples) < 2:
            return dict(status="few_bars", pairs=len(by_bar), review_tempo=False)
        votes, periods = [], []
        for i, j in examples:
            gap = (j-i)*meter
            votes.append(median([Fraction(t, gap) for link in by_bar[i, j]
                                 for t in link["lags"]]))
            periods.append(median([Fraction(link["guide_gap"]+t, gap)
                                   for link in by_bar[i, j] for t in link["lags"]]))
        fits.append((median(votes), median(periods)))
    errors, changes = [], []
    for (i, j), observed in by_bar.items():
        drift, period = fits[1-i % 2]
        gap = (j-i)*meter
        for link in observed:
            for delta in link["lags"]:
                error = max(abs(delta-drift*gap),
                            abs(link["guide_gap"]+delta-period*gap))
                errors.append(error)
            changes.append(drift*gap)
    worst = max(errors)
    sign = fits[0][0]*fits[1][0] > 0
    strength = max(abs(v) for v in changes)
    status = "inconsistent"
    if worst*1_000_000 <= 250*rate:
        status = "drift" if sign and strength*1_000_000 > 500*rate else "no_confirmed_drift"
    return dict(status=status, pairs=len(by_bar), review_tempo=status == "drift",
                measured_periods=[float(v) for _, v in fits],
                period_changes=[float(u) for u, _ in fits],
                checked=len(errors)//4, max_prediction_us=float(worst*1_000_000/rate),
                within=sum(e*1_000_000 <= 250*rate for e in errors),
                total_lags=len(errors))


def repeated_spacing(source, quarters, rate, *, beats_per_bar):
    """Use one sample guide per quarter, excluding any end marker.

    The test sees the original stereo waveform alone. Compare similar bar
    locations in both directions. Keep raw conflicting intervals for review.
    """
    rate, meter = _integer(rate), _integer(beats_per_bar)
    q = np.asarray(quarters)
    if (not 16000 <= rate <= 192000 or meter not in (3, 4)
            or not isinstance(source, np.ndarray) or source.ndim != 2 or source.shape[1] != 2
            or source.dtype.kind != "f" or q.ndim != 1 or q.dtype.kind not in "iu"
            or not len(q) or q[0] < 0 or int(np.max(q)) >= len(source)
            or np.any(np.diff(q.astype(np.int64)) < .24*rate)
            or not np.isfinite(source).all()):
        raise ValueError("Invalid source, timing or meter")
    ticks = q.astype(np.int64)
    # Even adjacent bars from different folds must not share a sample.
    half = (int(np.min(np.diff(ticks)))-1)//2 if len(q) > 1 else round(rate*.12)
    reach = min(round(rate*.095), half-round(.110*rate))
    radius = round(rate*.110)+reach
    pairs = [(i, i+d*meter) for d in (1, 2, 4, 8)
             for i in range(len(ticks)-d*meter)
             if ticks[i] > radius and ticks[i+d*meter]+radius <= len(source)]
    links = list(_measure(source, pairs, ticks, rate, reach))
    return dict(advisory_only=True, examined=len(pairs), links=links,
                summary=_summary(links, rate, meter))
