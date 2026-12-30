"""Distinguish a repeating layer from a repeating bass entrance.

The second passage has an independently identified event. Test the same
phrase offset in the first passage, keeping both readings even on failure.
A successful match of the high layer is *relative* evidence. Nothing in
this module supplies a new onset, role, clock, vote or permission to edit.
"""
from __future__ import annotations

import math
from numbers import Integral

import numpy as np
from scipy import signal


DURATIONS = (30, 45, 60)
WINDOWS = ((-15, -2), (0, 9), (0, 32), (6, 32))


def _int(value):
    if not isinstance(value, Integral) or isinstance(value, bool):
        raise ValueError("Expected integer samples")
    return int(value)


def displacements(rate):
    return [round(rate*d) for d in (0., -.017, .017, -.0005, .0005)]


def _layers(pcm, rate):
    def band(lo, hi):
        taps = signal.butter(4, (lo, hi), btype="bandpass", fs=rate, output="sos")
        return signal.sosfiltfilt(taps, pcm, axis=0)

    return band(26., 170.), band(4600., 11000.).mean(axis=1)


def _low(layer, rate):
    c = len(layer)//2

    def power(y):
        return round(float(10*np.log10(1.e-14+np.mean(y*y))), 6)

    output = []
    for ms in DURATIONS:
        n = round(ms*rate*.001)
        output.append([power(layer[c-n:c]), power(layer[c:c+n])])
    return output


def _search(clip, reference, rate, window):
    """Integer correlation on the whole interval with a distant-rival veto."""
    a, b = [round(ms*rate*.001)+len(clip)//2 for ms in window]
    reach = round(.030*rate)
    x, y = clip[a-reach:b+reach], reference[a:b]
    prefix = np.r_[0., np.cumsum(x*x)]
    energy = prefix[len(y):]-prefix[:-len(y)]
    norm = float(y@y)
    if norm <= 1.e-12*len(y):
        return None
    scale = np.sqrt(np.maximum(1.e-12*len(y), energy)*norm)
    scores = signal.correlate(x, y, "valid", method="fft")/scale
    scores[energy <= 1.e-12*len(y)] = -1.
    best = int(np.argmax(scores))
    if scores[best] <= -1. or best in (0, len(scores)-1):
        return None
    rival = np.max(scores[abs(np.arange(len(scores))-best)*4000 > rate])
    return [best-reach, round(float(scores[best]), 8), round(float(scores[best]-rival), 8)]


def _time(item, rate):
    if item is None:
        return None
    lag, score, margin = item
    if (abs(_int(lag)) >= round(.030*rate) or not -1. <= score <= 1.000001
            or not 0. <= margin <= 2.000001):
        raise ValueError("Invalid local maximum")
    return int(lag) if score >= .55 and margin >= .08 else None


def _phase(attempts, rate):
    before, during = [], []
    for delta, (step, controls) in zip(displacements(rate), attempts, strict=True):
        if _int(step) != delta:
            raise ValueError("Missing or reordered displacement")
        if len(controls) != len(WINDOWS):
            raise ValueError("Incomplete search windows")
        a, b, c, d = [_time(v, rate) for v in controls]
        before.append(None if a is None else a-delta)
        during.extend(None if t is None else t-delta for t in (b, c, d))
    if None in during or (max(during)-min(during))*4000 > rate:
        return "unconfirmed", None
    all_times = before+during
    stable = None not in before and (max(all_times)-min(all_times))*4000 <= rate
    return ("continuous" if stable else "after_only"), [min(during), max(during)]


def _bass(powers):
    target, reference = powers
    gaps, increase, advantage = [], [], []
    for _, (a, b), (c, d) in zip(DURATIONS, target, reference, strict=True):
        if any(isinstance(v, bool) or not math.isfinite(v) or not -140. <= v <= 12.
               for v in (a, b, c, d)):
            raise ValueError("Invalid band power")
        gaps.append(round(b-a, 6))
        increase.append(round(d-c, 6))
        advantage.append(round(d-b, 6))
    # Three durations and an absolute energy floor. A flat comparison
    # cannot prove the absence of percussion or defeat direct evidence.
    audible = min(p[1] for p in reference) > -60.
    if not audible or min(increase) < 6.:
        verdict = "reference_weak"
    elif max(gaps) <= 3. and min(advantage) >= 6.:
        verdict = "reference_only"
    elif min(gaps) >= 6. and min(p[1] for p in target) > -60.:
        verdict = "both_rise"
    else:
        verdict = "ambiguous"
    return dict(bass=verdict, target_db=gaps, reference_db=increase, contrast_db=advantage)


def assess(row, rate):
    """Rebuild the diagnostic judgement from complete, signed observations."""
    if not 32000 <= _int(rate) <= 96000:
        raise ValueError("Unsupported sample rate")
    category, delta = _phase(row["scans"], rate)
    if len(row["nulls"]) != 2:
        raise ValueError("Missing negative control")
    veto = 0
    for test in row["nulls"]:
        if len(test) != len(WINDOWS):
            raise ValueError("Incomplete negative control")
        _, b, c, d = [_time(v, rate) for v in test]
        if b is not None and c is not None and abs(b-c)*4000 <= rate:
            veto += 1
            if d is not None and (max(b, c, d)-min(b, c, d))*4000 <= rate:
                category, delta = "false_match", None
            elif category != "false_match":
                category, delta = "ambiguous_reversal", None
    return dict(advisory_only=True, playback_changed=False, role_changed=False,
                phase=category, relative_frames=delta, reversal_or_silence=veto, **_bass(row["powers"]))


def compare(pcm, target, reference, rate):
    """Compare two disjoint positions at the same hypothesized phrase time."""
    target, reference, rate = map(_int, (target, reference, rate))
    if (not 32000 <= rate <= 96000 or not isinstance(pcm, np.ndarray)
            or pcm.ndim != 2 or pcm.shape[1] != 2 or pcm.dtype.kind != "f"):
        raise ValueError("Expected stereo samples at the native clock")
    padding = round(.50*rate)
    if (abs(target-reference) <= 2*padding or min(target, reference) < padding
            or max(target, reference)+padding >= len(pcm)):
        raise ValueError("Insufficient independent context")
    views = [pcm[v-padding:v+padding+1].astype(float) for v in (target, reference)]
    if not all(np.isfinite(v).all() for v in views):
        raise ValueError("Non-finite audio")
    (lo_a, hi_a), (lo_b, hi_b) = [_layers(v, rate) for v in views]

    def search(x):
        return [_search(x, hi_b, rate, window) for window in WINDOWS]

    # Shift the target samples, never the measuring grid. No wrapped
    # sample is within 400 ms of the section used for the search.
    scans = [[step, search(np.roll(hi_a, step))] for step in displacements(rate)]
    nulls = [search(hi_a[::-1]), search(np.zeros_like(hi_a))]
    return dict(scans=scans, powers=[_low(lo_a, rate), _low(lo_b, rate)], nulls=nulls)
