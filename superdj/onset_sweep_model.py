"""Short decaying oscillators with free initial phase, pitch path and attack.

The first pass uses one direction in the stereo field. Three independent
background fits then predict both channels from the preceding waveform.
The model is deliberately local. It does not impose a tempo or drum time.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares


_RAD = .002*np.pi  # cycles per second -> radians per millisecond
_LO = [-25., -25., 8*_RAD, -230*_RAD, .003, .001, -4., .012]
_HI = [25., 25., 360*_RAD, 380*_RAD, .34, .30, 4., 5.]


def _tone(t, p, jac=False):
    a, b, w, q, k, d, at, rise = p
    age = (t-at)/rise
    bend = -np.expm1(-k*t)/k
    phase = t*w+q*bend
    s, c = np.sin(phase), np.cos(phase)
    amp = np.exp(-d*t)
    env = np.clip(age, 0., 1.)*amp
    carrier = a*s+b*c
    output = carrier*env
    if not jac:
        return output
    spin = (a*c-b*s)*env
    advance = -np.where((age > 0) & (age < 1), carrier*amp/rise, 0.)
    return np.column_stack((s*env, c*env, t*spin, bend*spin,
                            q*(t*(1.-k*bend)-bend)/k*spin, -t*output, advance, advance*age))


def _initial(y, t, hz):
    """Solve both quadratures analytically before fitting continuous parameters."""
    q = np.array([-15., 35., 75., 130., 200.])*_RAD
    w = np.maximum(18*_RAD, hz*_RAD-q*.5)
    phase = w[:, None]*t + q[:, None]*(-np.expm1(-.070*t)/.070)
    shapes = np.array([[-2., 2.], [-.25, 1.3], [0., .05], [.6, .35], [1., 2.]])
    env = np.exp(-t*.055)*np.clip((t-shapes[:, :1])/shapes[:, 1:], 0, 1)
    a = np.sin(phase)[:, None]*env
    b = np.cos(phase)[:, None]*env
    aa, bb, ab = (np.sum(v, axis=-1) for v in (a*a, b*b, a*b))
    ay, by = a@y, b@y
    det = aa*bb-ab*ab
    ac, bc = (bb*ay-ab*by)/det, (aa*by-ab*ay)/det
    i, j = np.unravel_index((ac*ay+bc*by).argmax(), aa.shape)
    return [ac[i, j], bc[i, j], w[i], q[i], .070, .055, *shapes[j]]


def _fit(model, starts, spatial=False):
    bounds = (_LO+[-10.], _HI+[10.]) if spatial else (_LO, _HI)
    guesses = (np.clip(p, np.array(bounds[0])+1.e-7, np.array(bounds[1])-1.e-7)
               for p in starts)
    return min((least_squares(model, p, jac=lambda z: model(z, True), bounds=bounds,
                              ftol=3.e-7 if not spatial else 1.e-6, x_scale="jac",
                              max_nfev=84) for p in guesses),
               key=lambda solve: solve.cost)


def _report(fit, at, rate):
    p = fit.x
    noise = float(np.mean(fit.fun**2)**.5)
    info = fit.jac.T@fit.jac
    jitter = noise*max(0., float(np.linalg.pinv(info)[6, 6]))**.5
    return dict(frame=int(at+round(p[6]*rate/1000)), noise=noise, sensitivity_ms=jitter,
                start_ms=float(p[6]), duration_ms=float(p[7]), decay=float(p[5]),
                sweep_hz=float(p[3]/_RAD), initial_hz=float((p[2]+p[3])/_RAD),
                iterations=fit.nfev, converged=bool(fit.success), condition=float(np.linalg.cond(info)))


def projected(x, at, angle, hz, rate):
    """A first estimate on the direction with the largest energy increase."""
    steps = np.arange(-round(.005*rate), round(.026*rate))
    steps = steps[(abs(steps) < .003*rate) | (steps % 5 == 0)]
    y = x[at+steps].astype(float)@np.array([np.cos(angle), np.sin(angle)])
    t = (steps+1)/rate*1000
    y /= max(1.e-8, np.mean(y[t >= 0]**2)**.5)

    def model(params, jac=False):
        v = _tone(t, params, jac)
        return v if jac else v-y

    fit = _fit(model, [_initial(y, t, max(40, min(200, hz)))])
    return _report(fit, at, rate), fit.x


def _innovation(z, length, order):
    """Estimate a two-channel predictor strictly before the attack search."""
    view = np.lib.stride_tricks.sliding_window_view(z, order+1, axis=0)
    view = view.transpose(0, 2, 1).reshape(len(z)-order, -1)
    a, b = view[:length, :-2], view[:length, -2:]
    gram = a.T@a
    penalty = np.eye(len(gram))*max(1.e-12, np.trace(gram)/len(gram)*1.e-6)
    coeff = np.linalg.solve(gram+penalty, a.T@b)
    residual = np.vstack((-coeff, np.eye(2)))
    noise = view[:length]@residual
    eigen, axes = np.linalg.eigh(noise.T@noise/length)
    whitening = axes/np.sqrt(np.maximum(eigen, max(1.e-11, eigen[-1]*.0003)))
    matrix = residual@whitening
    return view@matrix, matrix.reshape(-1, 2, 2)


def spatial(x, at, rate, seed, *, ms, order, pre):
    """Refit both channels, allowing the instrument to have its own direction."""
    width, tail = round(rate*pre), round(ms*.001*rate)
    z = x[at-width-order:at+tail].astype(float)
    z /= max(np.mean(z[-tail:]**2)**.5, 1.e-8)
    estimate, filt = _innovation(z, width-round(.0045*rate), order)
    steps = np.arange(-round(.005*rate)-order, tail)
    t = (steps+1)*1000/rate
    pos = np.flatnonzero(((abs(t) < 3) | (steps % 4 == 0)) & (steps >= steps[0]+order))
    raw = z[steps+width+order]
    measured = estimate[width+steps[pos]].ravel()
    lagged = pos[:, None]+np.arange(-order, 1)
    base = _tone(t, seed)
    axis = raw.T@base/max(1.e-8, base@base)
    norm = np.linalg.norm(axis)
    if norm <= .05 or np.mean(measured**2) < 1.e-10:
        return
    angle = np.arctan2(axis[1], axis[0])

    def model(params, jac=False):
        phase = params[-1]
        ray = np.array([np.cos(phase), np.sin(phase)])
        main = np.einsum("j,ijk->ik", ray, filt)
        v = _tone(t, params[:-1])
        if not jac:
            return (v[lagged]@main).ravel()-measured
        side = np.einsum("j,ijk->ik", np.array([-ray[1], ray[0]]), filt)
        j = _tone(t, params[:-1], True)
        d = np.einsum("mji,jk->mki", j[lagged], main)
        return np.column_stack((d.reshape(-1, 8), (v[lagged]@side).ravel()))

    start = np.r_[seed[:2]*norm, seed[2:], angle]
    starts = [start]+[np.r_[start[:6], t0, rise, angle]
                      for t0, rise in ((0., .20), (.10, 1.3), (-1.3, 1.5))]
    fit = _fit(model, starts, spatial=True)
    params = fit.x
    axis = np.array([np.cos(params[-1]), np.sin(params[-1])])
    delta = raw-_tone(t, params[:-1])[:, None]*axis
    raw_loss = np.mean(delta[t >= 0]**2)/max(1.e-12, np.mean(raw[t >= 0]**2))
    report = _report(fit, at, rate)
    fraction = report["noise"]/np.mean(measured**2)**.5
    return dict(report, fraction=float(fraction), raw_loss=float(raw_loss),
                angle=float(params[-1]), order=order, context_ms=round(pre*1000), body_ms=ms)
