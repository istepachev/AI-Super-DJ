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
    if proposal["method"] == "bass_slope" and t < prior:
        # A sustained oscillator may fit the body very well while placing
        # its leading edge before any measurable sample change.
        signal = _departure(pcm, t, rate)
        if not signal or min(signal) < 3.:
            return dict(primary, reason="weak_early_slope", contrasts=signal)
