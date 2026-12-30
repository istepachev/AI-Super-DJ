"""Fit a pitched attack after removing predictable stereo background.

A start is the first nonzero sample of a fitted linear attack ramp. We do
not impose a ramp duration, frequency, decay, panning, phase or grid time.
Intervals are in sample frames unless marked as seconds or milliseconds.
"""
from __future__ import annotations

from numbers import Integral

import numpy as np

from .onset_sweep_model import _innovation


def checked_cell(x, guide, width, prior, rate):
    """Validate stereo, full cell and the support of every background fit."""
    if (not isinstance(x, np.ndarray) or x.ndim != 2 or x.shape[1] != 2
            or x.dtype.kind != "f" or any(not isinstance(t, Integral) or isinstance(t, bool)
                                         for t in (guide, width, prior, rate) if t is not None)
            or guide is None or width is None or rate is None):
        return
    guide, width, rate = int(guide), int(width), int(rate)
    prior = None if prior is None else int(prior)
    if (not 32000 <= rate <= 96000 or not .04*rate <= width <= .5*rate
            or prior is not None and 2*abs(prior-guide) >= width):
        return
    half = (width-1)//2
    radius = half+round(.05*rate)
    if guide-radius < 0 or guide+radius >= len(x):
        return
    block = x[guide-radius:guide+radius+1]
    if not np.isfinite(block).all() or np.max(abs(block)) >= 1.:
        return
    return guide, half, prior, rate


def _profile(innovations, kernel, wave, lower, upper, max_rise, *, hop=1):
    """Residual sum of squares for a stereo attack at each integer origin.

    FIR coefficients are oldest first. Outside the tested interval the
    attack is zero before the ramp and at full strength after the ramp.
    With a linear ramp and a short FIR the quadratic loss has only a few
    diagonals. Use their moments to account for the exact filter response
    at BOTH corners. No rounding of the possible onset frames is needed.
    """
    n = len(innovations)
    if (innovations.shape != (n, 2) or wave.shape != (n, 2)
            or not 1 <= len(kernel) <= n or kernel.shape[1:] != (2, 2)
            or not 0 <= lower < upper or max_rise < 1 or hop < 1
            or upper-1+max_rise > n):
        raise ValueError("Invalid profile range")
    order = len(kernel)-1
    # Contribution of sample i to the innovation at time i + lag.
    impact = np.einsum("ni,kij->nkj", wave, kernel[::-1])
    shifted = np.zeros_like(impact)
    for lag in range(order+1):
        impact[n-lag:, lag] = 0.
        shifted[:n-lag, lag] = innovations[lag:]
    direct = -2.*np.sum(impact*shifted, axis=(1, 2))
    t = np.arange(1, n+1, dtype=float)

    def prefix(x):
        return np.r_[0., np.cumsum(x)]

    q = np.arange(lower, upper, dtype=int)[None, :]
    lengths = np.arange(1, max_rise+1, hop, dtype=int)[:, None]
    end = q+lengths
    full, linear = prefix(direct), prefix(t*direct)
    cost = ((linear[end]-linear[q])-q*(full[end]-full[q]))/lengths+full[-1]-full[end]
    for h in range(order+1):
        cross = np.zeros(n)
        cross[:n-h] = np.sum(impact[:n-h, h:]*impact[h:, :order+1-h], axis=(1, 2))
        if h:
            cross *= 2.
        a, b, c = prefix(cross), prefix(t*cross), prefix(t*t*cross)
        split = np.maximum(q, end-h)
        quad = c[split]-c[q]+(h-2*q)*(b[split]-b[q])+q*(q-h)*(a[split]-a[q])
        edge = (b[end]-b[split])-q*(a[end]-a[split])
        cost += quad/(lengths**2)+edge/lengths+a[-1]-a[end]
    return cost


def _oscillator(obs, filt, rate, hz, lo, hi):
    """Variable projection on the ringing section, time in milliseconds."""
    block = obs[lo:hi]
    u = np.arange(len(block))*1000./rate
    beta = hz*2.*np.pi/1000.
    decay = .045
    for _ in range(10):
        z = np.exp((-decay+1.j*beta)*u)
        p = np.column_stack((z.real, z.imag))
        coef, *_ = np.linalg.lstsq(p, block, rcond=1.e-7)
        err = block-p@coef
        v = p*u[:, None]
        v -= p@np.linalg.lstsq(p, v, rcond=1.e-7)[0]
        jac = np.column_stack(((v@coef).ravel(), (v@np.vstack((coef[1], -coef[0]))).ravel()))
        change = np.linalg.lstsq(jac, err.ravel(), rcond=1.e-7)[0]
        if abs(change[0])+abs(change[1]) < 1.e-5:
            break
        beta += float(np.clip(change[1], -.08, .08))
        decay = float(np.clip(decay-change[0], -.08, .32))
        if abs(beta*1000/(2*np.pi)-hz) > 90:
            return
    else:
        return
    # Invert the response at the measured, complex pole only. The
    # remaining audio never leaves its native samples or its own phase.
    pole = -decay+1.j*beta
    at = (np.arange(len(filt))+1-len(filt))*1000./rate
    mode = np.einsum("i,ijk->jk", np.exp(pole*at), filt)
    if np.linalg.cond(mode) > 1.e4:
        return
    direction = np.linalg.solve(mode.T, coef[0]-1.j*coef[1])
    phase = (np.arange(len(obs))-lo)*1000./rate
    wave = np.real(np.exp(pole*phase)[:, None]*direction)
    signal = np.sum((p@coef)**2)
    if signal < 1.e-10:
        return
    power = float(signal/max(1.e-12, np.sum(block**2)))
    eig = np.linalg.eigvalsh(np.real(direction[:, None]*direction.conj()[None, :]))
    if eig[-1] <= 0. or not np.isfinite(wave).all():
        return
    return wave, dict(hz=float(beta*1000/(2*np.pi)), decay=decay, quality=power,
                      coherence=float(1-eig[0]/eig[-1]))


def fit(x, at, hz, rate, *, order, pre, body, prior=None):
    """Try all frames twice. Only the first pass sparsifies rise durations.

    The second fit starts from the measured body, with no penalty for a
    distant frame. Reject a result on the edge or inside the prior tolerance.
    """
    if at-round(pre*rate)-order < 0 or at+round(.025*rate) > len(x):
        return
    before, keep = round(pre*rate), round(.009*rate)
    tail = round(.025*rate)
    raw = x[at-before-order:at+tail].astype(float)
    obs, filt = _innovation(raw, before-round(.006*rate), order)
    sigma = float(np.mean(obs[:before-round(.006*rate)]**2))*2.
    if sigma <= 1.e-8 or not np.isfinite(sigma):
        return
    obs = obs[before-keep:]
    lo = keep+round(.0065*rate)
    rise_limit = round(.004*rate)
    first, last = keep-round(.0045*rate), keep+round(.007*rate)
    model = _oscillator(obs, filt, rate, hz, lo, lo+round(body*rate))
    if not model:
        return
    wave, details = model
    if not (0 < details["decay"] < .25 and details["quality"] > .05):
        return
    coarse = _profile(obs, filt, wave, first, last, rise_limit, hop=max(1, round(.000125*rate)))
    _, jj = np.unravel_index(coarse.argmin(), coarse.shape)
    rough = first+int(jj)
    if not first < rough < last-1:
        return
    if prior is not None and abs(at+rough-keep-prior)*4000 <= rate:
        return
    lo = rough+round(.0045*rate)
    hi = min(len(obs), lo+round(body*rate))
    model = _oscillator(obs, filt, rate, details["hz"], lo, hi)
    if not model:
        return
    wave, latest = model
    cost = _profile(obs, filt, wave, first, last, rise_limit)
    ii, jj = np.unravel_index(cost.argmin(), cost.shape)
    start = first+int(jj)
    if not first < start < last-1:
        return
    rival = abs(np.arange(first, last)-start)*4000 > rate
    best = cost[ii, jj]
    confidence = float((np.min(cost[:, rival])-best)/sigma)
    raw_loss = -best/max(1.e-10, np.sum(obs[start:]**2))
    return dict(order=order, frame=at+start-keep, rise=int(ii+1), sharp=confidence,
                fit=float(raw_loss), initial=at+rough-keep, first=details, **latest)
