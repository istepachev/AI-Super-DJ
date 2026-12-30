"""Cross-check a strong corner by extrapolating only the preceding sound.

An abrupt end of a fade can dominate every edge filter. Require an increase
in the direction of the later carrier, as well as a genuinely unpredictable
first sample under several different linear predictors. No grid override.
"""
from __future__ import annotations

import numpy as np
from scipy import fft
from scipy.linalg import solve_toeplitz
from scipy.signal import lfilter


def _model(context, taps):
    """One predictor for both channels. Taper before autocorrelation."""
    z = context.copy()
    n = max(taps, round(len(z)/12))
    edge = np.sin(np.linspace(0, np.pi/2, n))**2
    z[:n] *= edge[:, None]
    z[-n:] *= edge[::-1, None]
    size = fft.next_fast_len(len(z)+taps, real=True)
    spec = fft.rfft(z, n=size, axis=0, workers=1)
    c = fft.irfft(np.sum(np.abs(spec)**2, axis=1), n=size, workers=1)[:taps+1]
    c[0] = max(c[0]*1.00000005, 1.e-12)
    return np.r_[1., -solve_toeplitz(c[:taps], c[1:])]


def _polarity(before, front, rate, hz):
    """The first half-cycle must support the sign of the detected slope."""
    if front[0] <= before[-1] or hz > 1500:
        return
    growth = []
    for span in (3, 6, 12, 24):
        n = max(2, round(span*rate/48000))
        t = np.arange(1, n+1)
        slope = float((front[:n]-before[-1])@t/(t@t))
        if slope <= 0:
            return
        growth.append(slope)
    # A slow carrier may need extra time to emerge from the previous note.
    # A fast one must already be audible at the very start.
    a, b, c = [round(n*rate/48000) for n in (6, 24, 80)]
    left, middle, right = [float(np.mean(z)) for z in (front[:a], front[a:b], front[b:c])]
    if min(middle, right) <= 0 or (hz > 240 and left <= 0):
        return
    if hz <= 240 and (left >= middle or middle >= right):
        return
    return dict(slopes=growth, averages=[left, middle, right])


def predicted_corner(pcm, at, prior, axis, hz, rate):
    """Keep the original sample index, never move it toward the prior."""
    length, look = round(.041*rate), round(.002*rate)
    if (at < length or at+look > len(pcm) or
            (prior is not None and abs(at-prior) > .010*rate)):
        return
    lead = pcm[at-length:at].astype(float)
    before = lead@axis
    front = pcm[at:at+look].astype(float)@axis
    bearing = _polarity(before, front, rate, hz)
    if not bearing:
        return
    segment = np.r_[before, front]
    fits = []
    for taps, window in ((8, .018), (24, .026), (40, .041)):
        order = round(taps*rate/48000)
        coeff = _model(lead[-round(window*rate):], order)
        residual = lfilter(coeff, [1.], segment)
        floor = np.mean(residual[length-round(.012*rate):length]**2)
        measured = residual[length:]/np.sqrt(max(floor, 1.e-14))
        attack = float(measured[:round(.0005*rate)].sum())
        if measured[0] <= 3 or attack <= 0 or not np.isfinite(measured).all():
            return
        fits.append(dict(order=order, samples=round(window*rate), impulse=float(measured[0]),
                         accumulated=attack, floor=float(floor)))
    return dict(bearing=bearing, predictions=fits)
