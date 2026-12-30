"""Preserve an already measured stereo attack when refinements conflict.

The broad high-frequency run and the beginning of a bass envelope can
both miss an earlier local edge. Keep competing evidence for listening.
No classification, vote or permission to alter playback is supplied here.
"""
from __future__ import annotations

import numpy as np


def _departure(pcm, t, rate):
    """Test local curvature in stereo, with the noise floor taken before it."""
    n = max(2, round(.0001*rate))
    radius, gap = round(.002*rate), round(.0005*rate)
    if t < radius+3 or t+gap > len(pcm):
        return []
    found = []
    for order in (2, 3):
        data = np.diff(pcm[t-radius-order:t+gap].astype(float), n=order, axis=0)
        background = data[:radius-gap]
        cov = background.T@background / len(background)
        ridge = max(1.e-12, float(np.trace(cov))*.001)
        spike = data[radius-n:radius+n+1]
        power = np.sum((spike@np.linalg.inv(cov+ridge*np.eye(2)))*spike, axis=1)
        found.append(float(np.sqrt(max(0., power.max()))))
    return found


def _competing_body(pcm, prior, proposed, rate):
    """Compare disjoint stereo bodies, never the guide distance as a score.

    A louder high-frequency tick can precede a fuller percussive event. A
    separate transient should not replace an existing time just because
    its spectral novelty was large. Check attacks, not the surrounding bed.
    """
    wins = [round(.001*rate*ms) for ms in (5, 10, 15)]
    if abs(prior-proposed) < wins[-1]:
        return
    if min(prior, proposed) < 0 or max(prior, proposed)+wins[-1] > len(pcm):
        return dict(reason="incomplete_body")
    ratios = []
    for length in wins:
        original, candidate = [float(np.mean(pcm[t:t+length].astype(float)**2))
                               for t in (prior, proposed)]
        if (not np.isfinite([original, candidate]).all() or
                max(original, candidate) < 1.e-10):
            return dict(reason="incomplete_body")
        ratios.append(candidate/max(original, 1.e-10))
    if sum(value > 1. for value in ratios) < 2:
        return dict(reason="competing_body", powers=ratios)


def _edge_power(pcm, t, rate, window_ms, *, high):
    """Energy ratio at this onset, with the difference aligned at the last sample."""
    n = round(rate * window_ms / 1000)
    order = 3 if high else 0
    if n < 2 or t < n + order or t + n > len(pcm):
        return None
    samples = pcm[t-n-order:t+n].astype(float)
    if order:
        samples = np.diff(samples, n=order, axis=0)
    before, after = [float(np.mean(x*x)) for x in (samples[:n], samples[n:])]
    if not np.isfinite([before, after]).all() or after < 1.e-12:
        return None
    return after / max(before, 1.e-12)


def new_noise_edge(pcm, t, rate):
    """A later ringing partial needs its own broadband attack above the tail."""
    levels = [_edge_power(pcm, t, rate, ms, high=True) for ms in (2, 4, 8)]
    return all(q is not None for q in levels) and sum(q >= 2. for q in levels) >= 2


def _rising_spectrum(pcm, t, rate):
    # A tonal sweep can generate spectral flux on a falling amplitude.
    # Require either the stereo body or its innovations to rise locally.
    for high in (False, True):
        ratios = [_edge_power(pcm, t, rate, ms, high=high) for ms in (1.5, 2, 3)]
        if all(r is not None for r in ratios) and sum(r > 1. for r in ratios) >= 2:
            return True
    return False


def conflict(pcm, rate, prior, reason, proposal):
    """Return a structured veto only. No replacement is chosen here."""
    if prior is None:
        return
    t = proposal["frame"]
    primary = dict(prior=int(prior), proposed=int(t), method=proposal["method"])
    if proposal["method"] in ("spectrum", "difference", "noise", "impulse", "step"):
        veto = _competing_body(pcm, prior, t, rate)
        if veto:
            return dict(primary, **veto)
    if (proposal["method"] == "spectrum" and reason == "outer_sweep"
            and not _rising_spectrum(pcm, t, rate)):
        return dict(primary, reason="sweep_without_rise")
    if (proposal["method"] == "tonal_decay" and reason == "masked_waveform"
            and 0 < (t-prior)*2000 <= rate):
        # A fitted decaying tone can start on the rising flank of the same
        # obscured hit. Overlapping uncertainty cannot establish a second edge.
        return dict(primary, reason="decay_inside_waveform")
    if reason not in ("original_stereo", "joint_stereo", "projected_stereo"):
        return
    if proposal["method"] == "curvature" and abs(t-prior)*2000 <= rate:
        # A nearby corner may just be the end of the same rise. Require
        # independent local evidence from both orders of stereo difference.
        signal = _departure(pcm, t, rate)
        if not signal or not np.isfinite(signal).all() or min(signal) < 10.:
            return dict(primary, reason="ambiguous_corner", contrasts=signal)
    if proposal["method"] == "sustained_broadband":
        # A nearby run inside two timing tolerances cannot, on its own,
        # separate a new attack from the continued rise of this attack.
        if any(abs(q-prior)*2000 <= rate for q in proposal["trials"]):
            return dict(primary, reason="overlapping_uncertainty")
    # A projected front may not be sample-local. Only direct or joint
    # stereo observations establish a competing contact in this interval.
    if (proposal["method"] == "bass_slope" and reason in ("original_stereo", "joint_stereo")
            and 0 < (t-prior)*4000 <= rate):
        return dict(primary, reason="slope_inside_stereo")
    if proposal["method"] == "bass_slope" and t < prior:
        # A sustained oscillator may fit the body very well while placing
        # its leading edge before any measurable sample change.
        signal = _departure(pcm, t, rate)
        if not signal or min(signal) < 3.:
            return dict(primary, reason="weak_early_slope", contrasts=signal)
