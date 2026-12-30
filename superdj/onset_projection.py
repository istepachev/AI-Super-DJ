"""Cross-check a low-frequency onset in a direction with predictable background.

Only the background preceding the fit determines this prediction filter.
Compare the filtered observations to a model passed through the very same
filter. All contact times stay in the original sample domain.
"""
from __future__ import annotations

import numpy as np

from . import onset_bass_profile as profile
from . import onset_low_body as body
from . import onset_sweep_model as sweep


_ORDERS = ((1, .040, .027), (4, .035, .034), (12, .042, .023))


def _causal_view(x, at, angle, hz, rate, order, pre, tail):
    n, m = round(.006*rate), round(tail*rate)
    train = round(pre*rate)
    w = np.array([np.cos(angle), np.sin(angle)])
    sig = x[at-n-train-order:at+m].astype(float)@w
    base = sig[:train+order]
    block = np.lib.stride_tricks.sliding_window_view(base, order+1)
    g = block.T@block
    a = g[:-1, :-1]
    eps = max(1.e-12, np.trace(a)/len(a)*1.e-5)
    h = np.r_[-np.linalg.solve(a+np.eye(len(a))*eps, g[:-1, -1]), 1.][::-1]
    t = (np.arange(-n, m)+1)*1000./rate
    sig /= max(1.e-8, np.mean(sig[-m:]**2)**.5)
    y = sig[train+order:]
    obs = np.convolve(sig[train:], h, mode="valid")
    scale = max(1.e-9, np.mean(obs**2)**.5)

    def model(params, jac=False):
        v = sweep._tone(t, params, jac)
        if jac:
            return np.column_stack([np.convolve(column, h)[:len(y)] for column in v.T])/scale
        return (np.convolve(v, h)[:len(y)]-obs)/scale

    fit = sweep._fit(model, [sweep._initial(y, t, max(40, min(200, hz)))])
    rep = sweep._report(fit, at, rate)
    rep["order"] = order
    rep["fraction"] = float(1.-rep["noise"]**2)
    rep["noise"] = float(np.mean((sweep._tone(t, fit.x)-y)**2)**.5)
    return rep, fit.x


def _projections(x, at, angle, hz, rate):
    observations = []
    for order, pre, duration in _ORDERS:
        report, params = _causal_view(x, at, angle, hz, rate, order, pre, duration)
        if not .35 <= report["fraction"] <= 1.:
            return
        observations.append(report)
    clocks = [v["frame"] for v in observations]
    if (max(clocks)-min(clocks))*8000 > rate:
        return
    return observations, params


def _measure(x, guide, half, prior, rate, shift):
    seed = body._search(x, guide, half, rate, shift)
    return profile.fit_group(x, guide, half, prior, rate, seed, body._VIEWS, "predicted_bass",
                             rival=body.repeated_body, projections=_projections)


def predicted_contact(x, guide, width, prior, rate):
    """Retain the full stereo support, two search lattices and rival veto."""
    return profile.confirm(x, guide, width, prior, rate, _measure)
