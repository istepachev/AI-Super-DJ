"""Cross-check low sweeps in sample units without a guide-centred time prior.

A strong isolated sweep can leave its largest slope after its true onset.
Fit all stereo innovations, including the two ends of the candidate ramp,
instead of treating the largest slope as the start of the instrument.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from . import onset_profile, onset_spatial
from .onset_sweep_model import _HI, _LO, _RAD, _innovation, _tone, projected


_VIEWS = ((2, .036, .026), (4, .041, .018), (6, .032, .024), (1, .025, .022))


def _filter(wave, kernel):
    """Apply the same two-channel FIR to samples or to each partial derivative."""
    if wave.ndim == 2:
        out = wave@kernel[-1]
        for i in range(1, len(kernel)):
            out[i:] += wave[:-i]@kernel[-1-i]
    else:
        out = np.einsum("ngi,ij->ngj", wave, kernel[-1])
        for i in range(1, len(kernel)):
            out[i:] += np.einsum("ngi,ij->ngj", wave[:-i], kernel[-1-i])
    return out


def _axis(p):
    return np.array([np.cos(p[-1]), np.sin(p[-1])])


def _estimate(x, at, rate, seed, order, pre, duration):
    """Alternate continuous carrier fits with discrete attack profiles."""
    before, keep, tail = round(pre*rate), round(.006*rate), round(duration*rate)
    raw = x[at-before-order:at+tail].astype(float)
    training = before-round(.0045*rate)
    obs, kernel = _innovation(raw, training, order)
    power = float(np.mean(obs[:training]**2))*2.
    if not np.isfinite(power) or power <= 1.e-8:
        return
    obs = obs[before-keep:]
    ticks = (np.arange(len(obs))+1-keep)*1000./rate
    base = _tone(ticks, seed)
    amplitude = raw[-len(obs):].T@base/max(1.e-10, base@base)
    theta = np.arctan2(amplitude[1], amplitude[0])
    bounds = (_LO+[-10.], _HI+[10.])
    start = np.r_[seed[:2]*np.linalg.norm(amplitude), seed[2:], theta]
    start = np.clip(start, np.asarray(bounds[0])+1.e-7, np.asarray(bounds[1])-1.e-7)

    def model(params, jac=False):
        axis = _axis(params)
        carrier = _tone(ticks, params[:-1])
        if not jac:
            return (_filter(carrier[:, None]*axis, kernel)-obs).ravel()
        gradients = _tone(ticks, params[:-1], True)[:, :, None]*axis
        angle = carrier[:, None]*np.array([-axis[1], axis[0]])
        data = np.concatenate((gradients, angle[:, None, :]), axis=1)
        return _filter(data, kernel).transpose(0, 2, 1).reshape(-1, 9)

    radius = round(.004*rate)
    lower, upper = keep-radius, keep+radius
    history = []
    for _ in range(3):
        fit = least_squares(model, start, jac=lambda z: model(z, True), bounds=bounds,
                            ftol=1.e-6, x_scale="jac", max_nfev=84)
        if not fit.success:
            return
        params = fit.x
        base = _tone(ticks, np.r_[params[:6], ticks[0]-1., .1])
        wave = base[:, None]*_axis(params)
        surface = onset_profile._profile(obs, kernel, wave, lower, upper, radius)
        i, j = np.unravel_index(surface.argmin(), surface.shape)
        frame = int(j)+lower
        rise = int(i)+1
        rival = abs(np.arange(lower, upper)-frame)*4000 > rate
        best = surface[i, j]
        separation = float((np.min(surface[:, rival])-best)/power)
        fraction = float(-best/max(1.e-12, np.sum(obs[frame:]**2)))
        if not lower < frame < upper-1 or rise == radius:
            return
        history.append([at+frame-keep, rise, separation, fraction, params[2:].tolist(), fit.nfev])
        stable = len(history) > 1 and history[-1][:2] == history[-2][:2]
        if stable or (abs(params[6]*rate/1000.-frame+keep) < 2
                      and abs(params[7]*rate/1000.-rise) < 2):
            break
        start = params.copy()
        start[6:8] = (frame-keep)*1000./rate, rise*1000./rate
    return history


def _measure(x, guide, half, prior, rate, shift):
    peaks = onset_spatial._scan(x, guide-half, guide+half+1, rate, shift)
    group = onset_spatial._group(peaks, rate)
    return fit_group(x, guide, half, prior, rate, group, _VIEWS, "sweep_profile")


def fit_group(x, guide, half, prior, rate, group, settings, method, *, rival=None, projections=None):
    """A scan is only a seed. Require the projected and stereo fits to agree."""
    if not group or group["rival"]*2 > group["score"]:
        return
    spec = onset_spatial._spectrum(x, group, rate)
    if (max(v["concentration"] for v in spec) < .60 or max(v["hz"] for v in spec) > 240
            or min(v["increase"] for v in spec) < 2):
        return
    at = group["seed"]
    if projections is None:
        first, seed = projected(x, at, group["axis"], spec[1]["hz"], rate)
        readings = [first]
    else:
        fitted = projections(x, at, group["axis"], spec[1]["hz"], rate)
        if not fitted:
            return
        readings, seed = fitted
        first = readings[-1]
    for vote in readings:
        if not np.isfinite([vote[k] for k in ("noise", "sweep_hz", "sensitivity_ms", "condition")]).all():
            return
        if (not vote["converged"] or vote["sweep_hz"] < 15 or vote["noise"] > .45
                or vote["sensitivity_ms"] > .125 or not vote["condition"] <= 1.e13
                or abs(vote["frame"]-guide) > half
                or prior is not None and abs(prior-vote["frame"])*4000 <= rate):
            return
    views, times = [], []
    for order, pre, duration in settings:
        estimates = _estimate(x, at, rate, seed, order, pre, duration)
        if not estimates:
            return
        frame, _, confidence, fraction, parameters, _ = estimates[-1]
        frequency, sweep, _, decay = parameters[:4]
        if not np.isfinite([confidence, fraction, frequency, sweep, decay]).all():
            return
        if (abs(frame-guide) > half or confidence < .5 or fraction < .015
                or not .005 < decay < .24 or not 35 < (frequency+sweep)/_RAD < 320
                or sweep/_RAD < 15 or prior is not None and abs(frame-prior)*4000 <= rate):
            return
        times.append(frame)
        if (max(times)-min(times))*4000 > rate or abs(frame-first["frame"])*4000 > rate:
            return
        views.append(dict(order=order, pre=pre, duration=duration, fits=estimates))
    trials = times+[v["frame"] for v in readings]
    support = [v["fits"][-1][2] for v in views]
    if (max(trials)-min(trials))*4000 > rate or np.median(support) < 2 or max(support) < 4:
        return
    if rival is not None and rival(x, guide, half, first["frame"], at, seed, rate):
        return
    result = dict(method=method, frame=sorted(times)[1], trials=trials, views=views,
                  seed=group, projected=first, spectra=spec, advisory_only=True)
    if projections is not None:
        result["projections"] = readings
    return result


def bass_contact(x, guide, width, prior, rate):
    """Require both energy scans and every amplitude and time fit to agree."""
    return confirm(x, guide, width, prior, rate, _measure)


def confirm(x, guide, width, prior, rate, locate):
    """Re-estimate everything, including the winning seed, half a hop away."""
    cell = onset_profile.checked_cell(x, guide, width, prior, rate)
    if cell is None:
        return
    guide, half, prior, rate = cell
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            left = locate(x, guide, half, prior, rate, 0)
            if not left:
                return
            right = locate(x, guide, half, prior, rate, round(.000125*rate)//2)
            if right:
                trials = left["trials"]+right["trials"]
                if (max(trials)-min(trials))*4000 <= rate:
                    return dict(left, trials=trials, alternative=right)
    except (np.linalg.LinAlgError, FloatingPointError):
        return
