"""Search an empty subdivision for one sharply defined low-frequency onset.

All positions in the search interval compete. A causal prediction
model learned before the cell is tested on its full stereo waveform.
Future audio cannot support a candidate. It can veto a different
location with strong evidence in the reverse-time model.
"""
from __future__ import annotations

import numpy as np

from .onset_step import confirm_step
from .onset_sweep_model import _innovation


def _scan(x, guide, width, rate, order, after):
    span = min(round(rate*.085), width//2)
    lo, hi = guide-span+1, guide+span
    n = round(rate*.040)
    if lo < n+order or hi+n+order >= len(x):
        return
    if after:
        past = x[hi:hi+n+order].astype(float)[::-1]
    else:
        past = x[lo-n-order:lo].astype(float)
    _, filt = _innovation(past, n, order)
    raw = x[lo-order:hi+order].astype(float)
    z = raw if not after else raw[::-1]
    tape = np.lib.stride_tricks.sliding_window_view(z, order+1, axis=0)
    obs = tape.transpose(0, 2, 1).reshape(len(tape), -1)@filt.reshape(-1, 2)
    h = np.cumsum(filt[::-1], axis=0).transpose(1, 0, 2).reshape(2, -1)
    view = np.lib.stride_tricks.sliding_window_view(obs, order+1, axis=0)
    flat = view.transpose(0, 2, 1).reshape(len(view), -1)
    gram = h@h.T
    if np.linalg.cond(gram) > 1.e8:
        return
    weights = np.linalg.solve(gram, h@flat.T).T
    power = np.sum(weights*(weights@gram), axis=1)
    i = int(power.argmax())
    rise = weights[i]*(-1 if after else 1)
    level = np.linalg.norm(rise)
    # A step at x[t] - x[t-1] still belongs to t after reversing both
    # channels. The reverse window starts with x[hi + order - 1].
    frame = hi-i if after else lo+i
    d = round(.00025*rate)
    other = float(np.max(np.r_[power[:max(0, i-d)], power[i+d+1:]]))
    strength = max(0., float(power[i]))**.5
    return dict(order=order, after=after, frame=frame, strength=strength,
                ratio=strength/max(1.e-14, max(0., other)**.5),
                amplitude=float(level), axis=(rise/max(1.e-12, level)).tolist())


def _measure(x, guide, width, rate):
    orders = [max(4, round(rate*c/48000)) for c in (6, 14, 26)]
    peaks = []
    for order in orders:
        value = _scan(x, guide, width, rate, order, False)
        if value is None or value["strength"] < 8 or value["ratio"] < 2:
            return
        peaks.append(value)
    times = [q["frame"] for q in peaks]
    if (max(times)-min(times))*20000 > rate:
        return
    at = sorted(times)[1]
    if 2*abs(at-guide) >= width:
        return
    rays = np.array([v["axis"] for v in peaks])
    if (rays@rays.T).min() < .98:
        return
    axis = rays.mean(axis=0)
    axis /= np.linalg.norm(axis)
    reverse = []
    for order in orders:
        view = _scan(x, guide, width, rate, order, True)
        if view is None:
            return
        if view["strength"] >= 8 and view["ratio"] >= 2 and abs(view["frame"]-at)*4000 > rate:
            return
        reverse.append(view)
    report = confirm_step(x, guide, width, None, rate, at, peaks, axis)
    if report:
        return dict(report, method="isolated_step", reverse=reverse)


def isolated_step(x, guide, width, rate):
    """Require a full margin and an unambiguous low-frequency body."""
    if not 32000 <= rate <= 96000 or x.ndim != 2 or x.shape[1] != 2:
        return
    span = min(round(rate*.085), width//2)
    margin = span+round(.043*rate)
    if (span < round(.010*rate) or guide-margin < 0 or guide+margin > len(x)
            or not np.isfinite(x[guide-margin:guide+margin]).all()):
        return
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            return _measure(x, guide, width, rate)
    except (np.linalg.LinAlgError, FloatingPointError):
        return
