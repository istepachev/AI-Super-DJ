"""Re-check late broadband estimates in the presence of a noisy pickup."""
import numpy as np

from .pulse_foreground import _change, _correlation
from .pulse_masked import _confirm


def _whitened_slope(velocity, h, rate):
    pre = velocity[:h-round(.0017*rate)]
    cov = pre.T@pre/len(pre)
    energy, axes = np.linalg.eigh(cov)
    floor = max(1.e-10, energy[-1]*.0001)
    white = velocity@(axes/np.sqrt(np.maximum(energy, floor)))
    part = white[h:h+round(.002*rate)]
    power, modes = np.linalg.eigh(part.T@part)
    if power[-1] < max(20*len(part), .94*power.sum()):
        return None
    return white@modes[:, -1]


def _change_point(z, h, rate):
    starts = []
    step = round(.0003*rate)
    for k in (-3, -2, -1, 0, 1):
        arrival = _change(z, h+k*step, rate)
        if arrival is not None:
            starts.append(int(arrival))
    if len(starts) < 3:
        return None
    mid = int(np.median(starts))
    nearby = [v for v in starts if abs(v-mid)*1.e6 <= 45*rate]
    if len(nearby) < 3:
        return None
    return int(np.median(nearby)), starts


def _noise_like(s, rate):
    if np.mean(s[:-1]*s[1:] < 0) < .35:
        return False
    offsets = np.arange(round(.0002*rate), round(.001*rate))
    autocorr = np.correlate(s, s, 'full')[len(s)-1+offsets]
    return np.max(abs(autocorr)) < .5*(s@s)


def noisy_pickup(x, y, at, rate):
    """Correct a late envelope mark only after an audible two-channel rise.

    The isolated variance change needs support at distinct search origins,
    an early independent rise in both signals and two unique phase matches.
    Earlier musical pickups can be loud in one channel of the original.
    """
    if at < round(.070*rate) or at+round(.068*rate) > len(y):
        return None
    h = round(.010*rate)
    tail = round(.005*rate)
    raw, layer = [np.diff(t[at-h-1:at+tail].astype(float), axis=0) for t in (x, y)]
    isolated = _whitened_slope(layer, h, rate)
    if isolated is None or not _noise_like(isolated[h:h+round(.002*rate)], rate):
        return None
    result = _change_point(isolated, h, rate)
    if not result:
        return None
    k, starts = result
    delta = k-h
    if not .00025*rate < -delta <= .0015*rate:
        return None
    stereo = _whitened_slope(raw, h, rate)
    if stereo is None:
        return None
    width = round(.0004*rate)
    body = round(.0015*rate)
    for z in (stereo, isolated):
        noise = max(1.e-9, np.mean(z[k-3*width:k]**2))
        if (np.mean(z[k:k+width]**2) < 4*noise
                or np.mean(z[k:k+body]**2) < 12*noise
                or not _noise_like(z[k:k+round(.002*rate)], rate)):
            return None
    scores = [_correlation(raw[k:k+w], layer[k:k+w]) for w in (width, body)]
    if not (scores[0] >= .85 and scores[1] >= .94):
        return None
    frame = at+delta
    evidence = _confirm(x, y, frame, rate)
    if len(evidence) < 2:
        return None
    return frame, dict(shift=delta, layer_votes=[k0-h for k0 in starts],
                       correlations=[float(v) for v in scores], support=evidence)
