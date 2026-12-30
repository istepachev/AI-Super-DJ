"""Counterfactual energy curves on isolated decks, without vocal estimates.

Sweep the actual mixer's middle strength ladder in a diagnostic calculation
only. A positive result is a sensitivity warning, not permission to change
the mixer's decision, to skip separation or to publish the tested signal.
"""
from __future__ import annotations

import math

import numpy as np

from . import mid_energy, mixing, onset_foreground, onset_route


def specimens(a, b, frames, rate):
    """Yield the control then all eight independent power options."""
    marks = [onset_route._integer(v) for v in frames]
    control, proof = onset_foreground.probe(a, b, marks, rate)
    if proof["balanced"]:
        raise ValueError("The reference must be the complementary handoff")
    n, beats = len(a), proof["beats"]
    phase = np.interp(np.arange(n), marks, np.arange(len(marks))*.25)/beats
    phase[-1] = 1.
    curves, _ = mixing.envelopes(n, beats, beat_phase=phase, style="zhilin")
    low_a, mid_a, high_a = mixing.split_bands(a, rate, 180.)
    low_b, mid_b, high_b = mixing.split_bands(b, rate, 180.)
    bass = low_a*curves["bass_out"]+low_b*curves["bass_in"]
    high = high_a*curves["high_out"]+high_b*curves["high_in"]
    for k in range(9):
        strength = k/8.
        plan = dict(law=mid_energy.LAW, applied=k != 0, strength=strength,
                    maximum_source_gain=1., maximum_pair_gain_sum=math.sqrt(2.), frames=n)
        g = mid_energy.apply_report(curves, dict(adaptive_mid_energy=plan))
        y = bass.copy()
        y += mid_a*g["mid_out"]+mid_b*g["mid_in"]
        y += high
        y = y.astype("float32")
        if not k and not np.array_equal(y, control):
            raise ValueError("Cannot reproduce the reference handoff")
        if not np.isfinite(y).all() or not np.array_equal(y[[0, -1]], control[[0, -1]]):
            raise ValueError("Unstable signal or changed endpoint")
        yield k, y
