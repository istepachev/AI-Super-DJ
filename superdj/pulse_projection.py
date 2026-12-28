"""Verify the time of a tonal percussion edge obscured by other instruments.

Estimate the short carrier on the separated layer. Find its delay in the
unmodified stereo recording by generalized least squares, allowing different
positive gains in the two channels. Only the time of arrival is returned.
There is no resynthesis or time warp of the recording.
"""
from itertools import combinations

import numpy as np
from scipy import fft

from .pulse_spectral import _axis_fit, _carrier, _starting_point


def _template(y, t, rate):
    offsets = np.arange(-round(rate*.004), round(rate*.015))
    raw = y[t+offsets].astype(float)
    tau = offsets*1000./rate
    body = raw[tau >= 0.]
    _, eig = np.linalg.eigh(body.T@body)
    axis = eig[:, -1]
    samples = raw@axis
    strength = np.mean(samples*samples)**.5
    if strength < .001 or np.min(np.abs(axis)) < 1.e-5:
        return
    samples /= strength
    peak = int(abs(fft.rfft(samples*(offsets >= 0), n=rate//10, workers=1))[4:].argmax())+4
    if peak > 180:
        return
    seed = _starting_point(tau, samples, peak*10.)
    if not seed or seed[0] > .60:
        return
    fit = _axis_fit(tau, samples, *seed[1:])
    if not fit.success:
        # A steep rise can pin the envelope to a sample boundary while
        # its shape is still converging. Test timing stability separately.
        prior = fit
        fit = _axis_fit(tau, samples, prior.x, seed[2])
        if (abs(fit.x[-2]-prior.x[-2]) > .025 or fit.cost > prior.cost
                or fit.cost < .995*prior.cost):
            return
    sig = _carrier(tau, fit.x, 1., False)
    residual = float(np.mean((samples-sig)**2)**.5)
    delay = round(fit.x[-2]*rate/1000+1)
    if (fit.status < 0 or not np.isfinite(residual) or residual > .16
            or abs(delay)*1.e6 > 180*rate):
        return
    return sig*strength, axis, dict(fit_delay=int(delay), error=residual, peak_hz=peak*10,
                                    rise_ms=float(fit.x[-1]))


def _inverse(prior, rate, n, ridge, floor, duration):
    step = round(rate*duration)
    patches = np.lib.stride_tricks.sliding_window_view(prior, step, axis=0)[::step//4]
    tap = np.hanning(step)
    spectrum = fft.rfft(patches*tap, n=n, axis=-1, workers=1).transpose(2, 1, 0)
    cov = spectrum@spectrum.conj().transpose(0, 2, 1)/(len(patches)*(tap@tap))
    a, b, d = cov[:, 0, 0].real, cov[:, 0, 1], cov[:, 1, 1].real
    reg = ridge*(a+d)+max((a+d).mean()*floor, 1.e-11)
    det = (a+reg)*(d+reg)-abs(b)**2
    inv = np.empty_like(cov)
    inv[:, 0, 0], inv[:, 0, 1] = (d+reg)/det, -b/det
    inv[:, 1, 0], inv[:, 1, 1] = -b.conj()/det, (a+reg)/det
    return inv


def _gain_fit(H, dot):
    # For a 2D box the constrained optimum is interior or on one of four
    # edges. Clamping a single unconstrained fit misses correlated channels.
    quiet, bright = .48, 1.77
    candidates = [np.clip(dot@np.linalg.inv(H), quiet, bright)]
    for j in (0, 1):
        for u in (quiet, bright):
            v = 1-j
            A = np.empty_like(dot)
            A[:, j] = u
            A[:, v] = np.clip((dot[:, v]-u*H[j, v])/H[v, v], quiet, bright)
            candidates.append(A)
    A = np.stack(candidates)
    scores = ((2*dot-A@H)*A).sum(axis=2)
    return A, scores


def _estimate(X, B, prior, axis, n, rate, ridge, floor, duration):
    reach = round(rate*.022)
    W = _inverse(prior, rate, n, ridge, floor, duration)
    terms = np.einsum("kij,kj->ki", W, X)
    cc = fft.irfft(B.conj()[:, None]*terms, n=n, axis=0, workers=1)
    dot = np.r_[cc[-reach:], cc[:reach+1]]*axis
    mult = abs(B)**2/n
    mult[1:] *= 2
    if n%2 == 0:
        mult[-1] /= 2.
    H = np.einsum('k,kij->ij', mult, W.real)*np.outer(axis, axis)
    amp, scores = _gain_fit(H, dot)
    curve = scores.max(axis=0)
    if not np.all(np.isfinite(curve)):
        return
    p = int(curve.argmax())
    other = abs(np.arange(len(curve))-p) > int(rate*.00025)
    margin = float(curve[p]-curve[other].max())
    if abs(p-reach)*1.e6 > 250*rate or curve[p] < 25. or margin < 3.:
        return
    return dict(lag=p-reach, power=float(curve[p]), margin=margin,
                gain=amp[scores[:, p].argmax(), p].tolist(), window_ms=duration*1000)


def verify_tone(x, y, t, rate):
    """Require two isolated maxima under different estimates of background colour."""
    w = round(.052*rate)
    if t < round(.060*rate) or t+w > min(len(x), len(y)):
        return
    model = _template(y, t, rate)
    if not model:
        return
    sig, axis, info = model
    n = fft.next_fast_len(2*w)
    base = np.zeros(n)
    pos = w-round(.004*rate)
    win = np.clip(np.arange(len(sig))[::-1]/(rate*.004), 0, 1)
    win *= win*(3-2*win)
    base[pos:pos+len(sig)] = sig*win
    raw = x[t-w:t+w].astype(float)
    ramp = np.sin(np.linspace(0, np.pi/2, round(rate*.009)))**2
    raw[:len(ramp)] *= ramp[:, None]
    raw[-len(ramp):] *= ramp[::-1, None]
    X = fft.rfft(raw, n=n, axis=0, workers=1)
    B = fft.rfft(base, n=n, workers=1)
    prior = x[t-round(.060*rate):t-round(.002*rate)].astype(float)
    observations = []
    for options in ((.0001, .000001, .010), (.00012, .0000001, .019),
                    (.00008, .00000005, .024), (.0001, .00000003, .007)):
        proof = _estimate(X, B, prior, axis, n, rate, *options)
        if proof:
            observations.append(proof)
    for a, b in combinations(observations, 2):
        if abs(a["lag"]-b["lag"])*1.e6 <= 150*rate:
            return dict(info, method="spectral_projection", matches=[a, b])
