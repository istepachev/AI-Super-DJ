"""Confirm attenuated rhythmic edges via regularised cross-power spectra.

Separation can suppress a tonal attack by tens of dB. The stereo phase
relationship can still identify it. Keep the observations distinct from
isolated kicks. Never accept silence, a sustained carrier, an ambiguous
cycle, or a lag outside the physical timing tolerance.
"""
from itertools import combinations

import numpy as np
from scipy import fft


def _window(z, width):
    samples = np.diff(z.astype(float), axis=0)
    taper = np.sin(np.linspace(0., .5*np.pi, width))**2
    samples[:width] *= taper[:, None]
    samples[-width:] *= taper[::-1, None]
    return samples


def _measure(x, y, t, rate, ms):
    margin = round(.026*rate)
    reach = round(.022*rate)
    pre, post = round(.004*rate), round(.001*rate*ms)
    xx = _window(x[t-pre:t+post], pre)
    yy = _window(y[t-pre-margin:t+post+margin], pre)
    n = fft.next_fast_len(len(yy))
    u = fft.rfft(xx, n=n, axis=0, workers=1)
    v = fft.rfft(yy, n=n, axis=0, workers=1)
    x_power = np.sum(abs(u)**2, axis=1)+1.e-13
    y_power = np.sum(abs(v)**2, axis=1)+1.e-13
    hz = fft.rfftfreq(n, 1./rate)
    peak = float(hz[x_power.argmax()])
    band = abs(hz-peak) <= 180.
    concentration = float(x_power[band].sum()/x_power.sum())
    ratio = float(np.sqrt(y_power[band].sum()/x_power[band].sum()))
    # Do not let a nearly absent tone, mains hum or the DC bins in a quiet
    # passage determine either the strength or the phase of a detection.
    if peak < 40. or concentration < .30 or not .0005 <= ratio <= 2.4:
        return
    low = max(24., peak*.1)
    weights = 1./(1.+15.*np.maximum(0., (low-hz)/low))
    weights /= np.sqrt((x_power+1.e-5*x_power.max())*(y_power+1.e-5*y_power.max()))
    cross = (u.conj()*v).sum(axis=1)
    values = fft.irfft(weights*cross, n=n, workers=1)[margin-reach:margin+reach+1]
    normal = np.sqrt((weights@x_power)*(weights@y_power))*2./n
    score = values/max(normal, 1.e-15)
    p = int(score.argmax())
    other = abs(np.arange(len(score))-p)*1.e6 > 250*rate
    gap = float(score[p]-score[other].max())
    if abs(p-reach)*1.e6 > 125*rate or score[p] < .035 or gap < .007:
        return
    return dict(window_ms=ms, lag=p-reach, peak_hz=peak, concentration=concentration,
                gain=ratio, correlation=float(score[p]), margin=gap)


def weak_partial(x, y, t, rate):
    """Call only for stable, independently measured rises on the source."""
    before, after = round(.031*rate), round(.058*rate)
    if t < before or t+after > min(len(x), len(y)):
        return
    end = t+round(.015*rate)
    if np.max(abs(y[t:end])) < .0001 or np.max(abs(x[t:end])) < .003:
        return
    # Correlation alone also matches common steady leakage into both
    # channels. Insist on a fresh component and on different window sizes.
    fresh = np.diff(x[t-1:end].astype(float), axis=0)
    old = np.diff(x[t-round(.016*rate):t-round(.001*rate)].astype(float), axis=0)
    rise = float(10*np.log10(max(1.e-14, np.mean(fresh*fresh))/max(1.e-14, np.mean(old*old))))
    rise_raw = float(10*np.log10(max(1.e-14, np.mean(x[t:end].astype(float)**2))/
                       max(1.e-14, np.mean(x[t-round(.016*rate):t-round(.001*rate)].astype(float)**2))))
    if max(rise, rise_raw) < 6.:
        return
    hits = []
    for length in (31, 16, 10):
        proof = _measure(x, y, t, rate, length)
        if proof:
            hits.append(proof)
    for a, b in combinations(hits, 2):
        if abs(a["lag"]-b["lag"])*1.e6 <= 100*rate and abs(a["peak_hz"]-b["peak_hz"]) <= 90:
            return dict(method="phase_onset", matches=[a,b], rise_db=max(rise, rise_raw))
