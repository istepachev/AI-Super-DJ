"""Locate the start of a broadband burst following a weak precursor.

A loud, spatially coherent burst can follow the old listening focus by a
fraction of a millisecond. Estimate a stationary noise floor on both
channels, then vary both the differencing order and the power model. A
short independent change-point likelihood must agree with the long
windows. This is a listening proposal and never a new drum classification.
"""
from __future__ import annotations

import numpy as np


def _local(v, n, radius, rate, floor):
    # Re-estimate the two variances locally from short windows. This
    # follows neither the long-window fit nor an amplitude crossing.
    a, b = round(.0003*rate), round(.0005*rate)
    cs = np.r_[0., np.cumsum(v*v)]
    i = np.arange(n-radius, n+radius+1)
    left = np.maximum(1.e-12, (cs[i]-cs[i-a])/a)
    right = np.maximum(1.e-12, (cs[i+b]-cs[i])/b)
    combined = (a*left+b*right)/(a+b)
    score = (a+b)*np.log(combined)-a*np.log(left)-b*np.log(right)
    score[(right < left*4) | (right < floor*.015)] = 0.
    k = int(score.argmax())
    if not k or k == len(i)-1 or score[k] < 16:
        return
    return int(i[k]-n), float(score[k])


def _view(x, centre, rate, order):
    n, radius, width = (round(t*rate) for t in (.010, .0015, .009))
    delta = np.diff(x[centre-n-order:centre+n].astype(float), n=order, axis=0)
    past, future = delta[n-width:n-radius], delta[n+radius:n+width]
    noise, vectors = np.linalg.eigh(past.T@past/len(past))
    transform = vectors/np.sqrt(np.maximum(noise, max(noise[-1]*3.e-5, 1.e-14)))
    u = future@transform
    variance, basis = np.linalg.eigh(u.T@u/len(u))
    contrast = float(variance[-1]/max(.1, variance[0]))
    if contrast < 40:
        return
    axis = transform@basis[:, -1]
    axis /= np.linalg.norm(axis)
    floor = max(float(np.mean((past@axis)**2)), 1.e-14)
    energy = float(np.mean((future@axis)**2))
    if energy < max(1.e-10, 100*floor):
        return
    signal = delta@axis
    local = _local(signal, n, radius, rate, energy)
    if local is None:
        return
    # A ringing tone and a single click are not a sustained noise burst.
    spectrum = np.abs(np.fft.rfft(signal[n+radius:n+width]*np.hanning(width-radius)))**2
    participation = float(spectrum.sum()**2/max(1.e-40, spectrum@spectrum))
    if participation < 5:
        return
    power = signal**2
    segment = power[n-radius:n+radius]
    times = []
    for factor in (.1, .25, .5, 1.):
        active = energy*factor
        ll = (1./floor-1./active)*segment-np.log(active/floor)
        k = int(np.argmin(np.r_[0., ll.cumsum()]))
        if not 0 < k < len(ll):
            return
        times.append(centre+k-radius)
    stamp = n+times[0]-centre
    block = round(.00025*rate)
    before = power[stamp-3*block:stamp]
    attack = power[stamp:stamp+6*block].reshape(6, block).mean(axis=1)
    if (before.mean() > 5*floor or before.max() > .05*attack.mean()
            or attack.min() < 25*floor or attack.max() > 80*attack.min()):
        return
    return dict(order=order, trials=times+[centre+local[0]], likelihood=local[1],
                energy_ratio=energy/floor, contrast=contrast, bands=participation,
                direction=axis.tolist(), floor=floor, attack=attack.tolist())


def noise_edge(source, guide, width, prior, rate):
    if (prior is None or not 32000 <= rate <= 96000 or
            min(prior, len(source)-prior) < round(.013*rate) or
            2*abs(prior-guide) >= width or source.ndim != 2 or source.shape[1] != 2):
        return
    radius = round(.012*rate)
    if not np.isfinite(source[prior-radius:prior+radius]).all():
        return
    probes, trials = [], []
    try:
        with np.errstate(divide="raise", over="raise", invalid="raise"):
            for shift in (0, -round(.00025*rate), round(.00025*rate)):
                for order in (2, 4, 6):
                    view = _view(source, prior+shift, rate, order)
                    if view is None:
                        return
                    probes.append(dict(view, shift=shift))
                    trials.extend(view["trials"])
                    if ((max(trials)-min(trials))*4000 > rate or
                            (min(trials)-prior)*4000 <= rate or max(trials)-prior >= rate*.00145
                            or any(2*abs(t-guide) >= width for t in trials)):
                        return
    except (np.linalg.LinAlgError, FloatingPointError):
        return
    return dict(method="noise_edge", frame=sorted(trials)[len(trials)//2],
                trials=trials, views=probes, advisory_only=True)
