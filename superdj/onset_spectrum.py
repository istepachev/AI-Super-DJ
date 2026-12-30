"""An independent stereo witness for a weak time-domain derivative.

Require three non-overlapping bands in *both* channels and at all three
durations. Never average channel lags or outvote a competing arrival.
"""
from __future__ import annotations

import numpy as np

from . import attack_readback as rb
from .source_deck_fronts import _match


def _raw(source, deck, n, rate):
    """Repeat the two raw searches beyond a possible endpoint maximum."""
    radius = round(rate*.017)
    probes = []
    for left, right in ((.0024, .0051), (.0045, .0086)):
        a, b = round(rate*left), round(rate*right)
        for order in (0, 1):
            ref = np.diff(source[n-a:n+b], n=order, axis=0)
            span = np.diff(deck[n-a-radius:n+b+radius], n=order, axis=0)
            ref = ref-ref.mean(axis=0)
            if np.mean(ref**2) < 1.e-10:
                return
            pos, score, rival = _match(span, ref, round(rate*.0014))
            if pos in (0, 2*radius):
                return
            probes.append([pos-radius, score, score-rival, score >= .55 and score-rival >= .15])
    return probes


def stereo_witness(source, deck, frame, target, rate):
    """Require the same physical lag on disjoint bands for each stereo side."""
    n = round(.097*rate)
    a, b = rb._extract(source, frame, n), rb._extract(deck, target, n)
    if a is None or b is None:
        return
    raw = _raw(a, b, n, rate)
    if not raw:
        return
    xx, yy = rb._filtered(a, rate), rb._filtered(b, rate)
    channels = [rb._delay([z[:, ch:ch+1] for z in xx],
                          [z[:, ch:ch+1] for z in yy], n, rate) for ch in range(2)]
    bands = [k for k in range(len(xx)) if all(rb._full_band(p[k]) for p in channels)]
    if len(bands) < 3:
        return
    # Keep every strong result, even if it is an isolated dissent from
    # an otherwise inconclusive fourth band.
    shifts = [p[0] for channel in channels for band in channel for p in band if p[3]]
    shifts.extend(p[0] for p in raw if p[3])
    if (max(shifts)-min(shifts))*4000 > rate:
        return
    return dict(raw=raw, channels=channels, bands=bands, span=[min(shifts), max(shifts)])
