"""Estimate the onset of a tonal rise in a coloured stereo background.

Timing fits only. No replacement samples are made. The guide is used only
to bound the search. Fit the original PCM, first on its dominant axis, then
with either a temporal difference or the full stereo covariance by frequency.
Time parameters below are in milliseconds. Use a single transform worker.
"""

import numpy as np
from scipy import fft
from scipy.optimize import least_squares


def _carrier(t, parameters, window, jac):
    a, b, omega, depth, inv, decay, onset, rise = parameters
    em = np.expm1(-t*inv)
    phi = t+em/inv
    angle = omega*t-depth*phi
    s, c = np.sin(angle), np.cos(angle)
    wave = a*s+b*c
    age = (t-onset)/rise
    gain = window*np.exp(-t*decay)
    envelope = gain*np.clip(age, 0., 1.)
    signal = envelope*wave
    if not jac:
        return signal
    velocity = envelope*(a*c-b*s)
    speed = depth*(t*(1.+em)+em/inv)/inv
    change = -np.where((age > 0.) & (age < 1.), wave*gain/rise, 0.)
    return np.stack((envelope*s, envelope*c, velocity*t, -velocity*phi, velocity*speed,
                     -signal*t, change, change*age), axis=1)


def _starting_point(t, samples, hz):
    if hz < 265.:
        shapes = [(max(.22, 2*np.pi*hz*.001+extra), depth, .065)
                  for extra, depth in ((0., 0.), (.08, .26), (.21, .60), (.35, .91))]
        low, high, shallow, steep = .17, 2.1, -.8, 1.9
    else:
        f = 2*np.pi*hz*.001
        shapes = [(f, 0., .04)]
        low, high, shallow, steep = max(.05, f-.5), f+.5, -.35, .35
    bounds = ([-10., -10., low, shallow, .004, -.012, -4.8, .008],
              [10., 10., high, steep, .19, .3, 3.8, 5.])
    opts = []
    for frequency, depth, inv in shapes:
        phase = frequency*t-depth*(t+np.expm1(-t*inv)/inv)
        terms = np.stack([np.sin(phase), np.cos(phase)], axis=1)
        for start, duration in ((-.12, .2), (-.38, .8), (-.55, 1.6), (-1.5, 2.),
                                (.2, .64), (-3., .5), (-1., .04), (0., 2.6)):
            matrix = terms*(np.exp(-.053*t)*np.clip((t-start)/duration, 0., 1.))[:, None]
            coef = np.linalg.lstsq(matrix, samples, rcond=None)[0]
            cost = np.mean((matrix@coef-samples)**2)
            opts.append((cost, [*coef, frequency, depth, inv, .053, start, duration]))
    cost, params = min(opts, key=lambda x: x[0])
    if max(abs(params[0]), abs(params[1])) >= 10.:
        return None
    return cost, params, bounds


def _axis_fit(t, samples, params, bounds, alpha=0.):
    def model(p, jac=False):
        z = _carrier(t, p, 1., jac)
        if not jac:
            z -= samples
        return z[1:]-alpha*z[:-1]

    return least_squares(model, params, jac=lambda p: model(p, True), bounds=bounds,
                         x_scale="jac", max_nfev=32, ftol=3.e-7, xtol=3.e-7, gtol=3.e-7)


def _report(first, fit, at, rate, loss):
    if not np.all(np.isfinite(fit.x)) or not np.isfinite(loss):
        return None
    try:
        # Local sensitivity, not a bound on the physical measurement error.
        var = np.linalg.inv(fit.jac.T@fit.jac)[-2, -2]
        sensitivity = np.sqrt(abs(var)*np.mean(fit.fun**2))
    except np.linalg.LinAlgError:
        sensitivity = 1.
    if not np.isfinite(sensitivity):
        return None
    # The fitted zero is just before the first nonzero sample.
    stamp = lambda f: int(at)+round(.001*rate*f.x[-2]+1)
    return dict(first=stamp(first), frame=stamp(fit), sensitivity_us=float(sensitivity*1000),
                rise_ms=float(fit.x[-1]), residual=float(loss),
                initial_error=float(np.sqrt(np.mean(first.fun**2))))


def difference_fit(x, at, rate, hz):
    """Dominant direction relative to the sound preceding the attack."""
    t = np.arange(-round(.006*rate), round(.012*rate))
    raw = x[at+t].astype(float)
    t = t*1000./rate
    before = raw[t < -3.]
    eig, rot = np.linalg.eigh(before.T@before/len(before))
    white = raw@(rot/np.sqrt(np.maximum(eig, max(1.e-10, eig[-1]*.0001))))
    body = white[t >= 0.]
    _, modes = np.linalg.eigh(body.T@body)
    v = white@modes[:, -1]
    strength = np.mean(v[t >= 0.]**2)**.5
    if strength < 1.:
        return None
    s = v/strength
    seed = _starting_point(t, s, hz)
    if not seed or seed[0] > .60:
        return None
    first = _axis_fit(t, s, *seed[1:])
    fit = _axis_fit(t, s, first.x, seed[2], .985)
    return _report(first, fit, at, rate, np.sqrt(np.mean(fit.fun**2)))


def _weights(prior, rate, n, floor_ratio=.035, damping=.001):
    length = min(round(rate*.013), n)
    frames = np.lib.stride_tricks.sliding_window_view(prior, length, axis=0)[::length//4]
    taper = np.hanning(length)
    freq = fft.rfft(frames*taper, n=n, axis=-1, workers=1).transpose(2, 0, 1)
    cov = freq.conj().transpose(0, 2, 1)@freq/(len(frames)*np.sum(taper*taper))
    floor = max(2.e-8, np.mean(abs(cov))*floor_ratio)
    eig, modes = np.linalg.eigh(cov)
    weights = modes/np.sqrt(np.maximum(eig, floor+damping*eig[:, 1, None]))[:, None, :]
    return weights/np.sqrt(np.mean(abs(weights)**2))


def stereo_fit(x, at, rate, *, slope_end=None, floor_ratio=.035, damping=.001):
    """Whiten both channels using the preceding audio.

    For a separately established slope change, fit end time and duration
    instead of two free envelope boundaries. The onset is still estimated
    from the waveform. The supplied end is never itself the start.
    """
    t = np.arange(-round(.006*rate), round(.015*rate))
    raw = x[at+t].astype(float)
    t = t*1000./rate
    raw /= max(np.mean(raw**2)**.5, 1.e-6)
    body = raw[(t >= .1) & (t < 9.)]
    before = raw[t < -3.]
    _, angles = np.linalg.eigh(body.T@body/len(body)-before.T@before/len(before))
    direction = angles[:, -1]
    sig = raw@direction
    peak = int(abs(fft.rfft(sig*(t >= 0.), n=rate//10, workers=1))[4:].argmax())+4
    seed = _starting_point(t, sig, peak*10.)
    if not seed or seed[0] > 1.3:
        return None
    first = _axis_fit(t, sig, *seed[1:])
    start = np.insert(first.x, 2, np.arctan2(direction[1], direction[0]))
    limits = tuple(np.insert(side, 2, bound) for side, bound in zip(seed[2], (-10., 10.)))
    taper = np.minimum(np.clip((t+6.)/2., 0., 1.), np.clip((t.max()-t)/4.65, 0., 1.))
    taper *= taper*(3.-2.*taper)
    prior = x[at-round(.055*rate):at-round(.0035*rate)].astype(float)
    weights = _weights(prior, rate, len(t), floor_ratio, damping)
    target = fft.rfft(raw*taper[:, None], axis=0, workers=1)

    if slope_end is not None:
        end = (slope_end-at-1)*1000./rate
        limits[0][-2], limits[1][-2] = end-.009, end+.009

    def model(p, jac=False):
        params = np.concatenate((p[:2], p[3:]))
        if slope_end is not None:
            params[-2] -= params[-1]
        pan = np.array([np.cos(p[2]), np.sin(p[2])])
        signal = _carrier(t, params, taper, False)
        spectrum = fft.rfft(signal, workers=1)
        if not jac:
            residual = spectrum[:, None, None]*pan-target[:, None, :]
            return np.ascontiguousarray(residual@weights).view(float).ravel()
        gradients = _carrier(t, params, taper, True)
        if slope_end is not None:
            gradients[:, -1] -= gradients[:, -2]
        derivatives = fft.rfft(gradients.T, axis=1, workers=1).T
        matrix = np.empty((len(derivatives), 9, 2), dtype=complex)
        matrix[:, :2, :] = derivatives[:, :2, None]*pan
        matrix[:, 2, :] = spectrum[:, None]*[-pan[1], pan[0]]
        matrix[:, 3:, :] = derivatives[:, 2:, None]*pan
        return np.ascontiguousarray((matrix@weights).transpose(1, 0, 2)).view(float).reshape(9, -1).T

    # Try multiple envelope lengths. A single seed can settle on a late lobe.
    seeds = [start, np.r_[start[:-2], -.42, 1.05], np.r_[start[:-2], .05, 1.8]]
    if slope_end is not None:
        seeds = [np.r_[p[:-2], end, p[-1]] for p in seeds]
    fit = min((least_squares(model, p, jac=lambda q: model(q, True), bounds=limits,
                             x_scale="jac", max_nfev=28, ftol=3.e-6, gtol=5.e-6, xtol=3.e-6)
               for p in seeds), key=lambda r: r.cost)
    energy = np.sum(abs(target[:, None, :]@weights)**2)
    if slope_end is not None:
        # Convert the fit and its Jacobian back to the original coordinates.
        fit.x[-2] -= fit.x[-1]
        fit.jac[:, -1] += fit.jac[:, -2]
    return _report(first, fit, at, rate, 2*fit.cost/max(1.e-9, energy))
