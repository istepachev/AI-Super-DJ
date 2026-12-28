"""Recover a search grid from distributed bar and beat observations.

No position output by this module counts as an attack. Never replaces
explicit user cues, variable-tempo evidence or the native SYNC gate.
"""
from numbers import Integral, Real

import numpy as np

from .pulse_clock import _positions, subdivision_guides


def _period(stamps, approximate):
    # Estimate a tick from non-adjacent spans. A missed downbeat can
    # increase the number of ticks between observations without a bias.
    spans = []
    for gap in (6, 10, 14, 21):
        if len(stamps)<=gap:
            continue
        delta = stamps[gap:]-stamps[:-gap]
        n = np.rint(delta/approximate).astype(np.int64)
        valid = (n>0) & (abs(delta-n*approximate)<.22*approximate)
        spans.extend((delta[valid]/n[valid]).tolist())
    if len(spans)<6:
        raise ValueError('No stable periodic timing')
    return float(np.median(spans))


def _lattice(values, period, tol):
    phasor = np.mean(np.exp((2j*np.pi/period)*values))
    if abs(phasor)<.55:
        raise ValueError('Ambiguous period or alignment')
    origin = np.angle(phasor)*period/(2*np.pi)
    for _ in range(3):
        ids = np.rint((values-origin)/period).astype(np.int64)
        good = np.abs(values-origin-ids*period)<=tol
        if good.sum()<8 or good.mean()<.8:
            raise ValueError('Insufficient aligned observations')
        ids0 = ids[good]
        x = ids0-ids0.mean()
        if x@x==0:
            raise ValueError('Insufficient spread')
        period = float(x@values[good]/(x@x))
        origin = float(np.median(values[good]-period*ids0))
    return origin, period


def metrical_clock(beats, downbeats, bpm, rate, *, beats_per_bar):
    """For a steady source with missing or extra model markers.

    Return full bars inside the observed range. A proposed fundamental
    must also explain independent quarter labels between downbeats.
    """
    if (not isinstance(beats_per_bar,Integral) or beats_per_bar not in (3,4)
            or not isinstance(rate,Integral) or not 16000<=rate<=192000
            or not isinstance(bpm,Real) or not 55<=bpm<=220):
        raise ValueError('Invalid meter, tempo or rate')
    m = int(beats_per_bar)
    ticks, bars = _positions(beats), _positions(downbeats)
    if len(bars)<20 or len(ticks)<40:
        raise ValueError('Too few observations to reconstruct bars')
    nominal = 60/float(bpm)
    width = _period(bars, m*nominal)
    origin, period = _lattice(bars, width, min(.060,.15*nominal))
    if abs(period/m-nominal)>.025*nominal:
        raise ValueError('Conflicting declared meter and tempo')
    indices = np.rint((bars-origin)/period).astype(np.int64)
    residual = bars-origin-period*indices
    good = abs(residual)<=min(.045,.10*nominal)
    if good.mean()<.85:
        raise ValueError('No consistent bar clock')
    first, last = indices[good][[0,-1]]
    if last-first<16 or last-first>2048 or np.any(np.diff(indices[good])>4):
        raise ValueError('Timing gap or excessive length')
    # Hold out alternating groups of 8 bars. Do not let a strong ending
    # hide a different initial tempo or an unresolved phase change.
    groups = (indices-first)//8
    preds = []
    for fold in (0,1):
        sel = good & (groups%2==fold)
        if sel.sum()<5:
            raise ValueError('Insufficient separate sections')
        p, o = np.polyfit(indices[sel], bars[sel], 1)
        preds.append(o+p*np.array([first,last]))
    if np.max(np.abs(preds[0]-preds[1]))>min(.025,nominal*.08):
        raise ValueError('Unstable held-out measure timing')
    base = origin+period*first
    count = int(last-first)*m
    beat_ids = np.rint((ticks-base)*m/period).astype(np.int64)
    usable = (beat_ids>=0) & (beat_ids<count) & (beat_ids%m!=0)
    near = abs(ticks-base-beat_ids*(period/m))<=min(.045,nominal*.12)
    inside = np.unique(beat_ids[near & usable])
    if len(inside)<.8*(last-first)*(m-1):
        raise ValueError('Insufficient interior beat support')
    for k in range(0,count,16*m):
        end = min(k+16*m,count)
        present = np.count_nonzero((inside>=k)&(inside<end))
        if end-k>=4*m and present<.65*(end-k)*(m-1)/m:
            raise ValueError('Local interior beats contradict the clock')
    frames = np.rint((base+np.arange(count+1)*(period/m))*rate).astype(np.int64)
    if frames[0]<0 or np.min(np.diff(subdivision_guides(frames)))<.060*rate:
        raise ValueError('Proposed clock outside source or too fast')
    return dict(quarter_frames=frames.tolist(), beats_per_bar=m,
                bpm=60*m/period, supported_downbeats=int(good.sum()),
                interior_model_positions=len(inside), observed_bars=int(last-first),
                first_model_index=int(np.flatnonzero(good)[0]),
                last_model_index=int(np.flatnonzero(good)[-1]),
                excluded_model_downbeats=np.flatnonzero(~good).tolist(),
                unlabelled_quarter_indices=np.setdiff1d(np.arange(count),beat_ids[near]).tolist(),
                held_out_difference_seconds=float(np.max(abs(preds[0]-preds[1]))),
                scope="search guides only, no acoustic observations")
