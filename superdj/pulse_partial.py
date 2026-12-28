"""Source-weighted onset correlation for heavily filtered partials.

The strongest carrier in a separated stem may appear one period too late.
Restrict the comparison to energy present in the source. Seek the free
maximum over a wide lag range in several windows and reject cyclic aliases.
"""
from itertools import combinations

import numpy as np
from scipy import fft


def _partial_window(x, y, t, rate, ms, slope=False):
    pre = round(.001*rate)
    post = round(ms*rate/1000)
    margin = round(.028*rate)
    reach = round(.020*rate)
    source = x[t-pre:t+post].astype(float)
    layer = y[t-pre-margin:t+post+margin].astype(float)
    if slope:
        source, layer = np.diff(source, axis=0), np.diff(layer, axis=0)
    taper = np.sin(np.linspace(0., np.pi/2, pre))**2
    for z in (source, layer):
        z[:pre] *= taper[:, None]
        z[-pre:] *= taper[::-1, None]
    n = fft.next_fast_len(len(layer))
    u = fft.rfft(source, n, axis=0, workers=1)
    v = fft.rfft(layer, n, axis=0, workers=1)
    px = (abs(u)**2).sum(axis=1)+1.e-14
    py = (abs(v)**2).sum(axis=1)+1.e-14
    freq = fft.rfftfreq(n, 1./rate)
    peak = float(freq[px.argmax()])
    band = abs(freq-peak) <= 180.
    gain = float(np.sqrt(py[band].sum()/px[band].sum()))
    concentration = float(px[band].sum()/px.sum())
    if not 30. <= peak <= .47*rate or concentration < .45 or not .0005 <= gain <= 2.4:
        return
    weights = np.minimum(1., 500.*px/px.max())
    weights /= np.sqrt((px+.0001*px.max())*(py+.0001*py.max()))
    corr = fft.irfft(weights*(u.conj()*v).sum(axis=1), n, workers=1)[margin-reach:margin+reach+1]
    normal = np.sqrt((weights@px)*(weights@py))*2./n
    score = corr/max(normal, 1.e-15)
    p = int(score.argmax())
    other = abs(np.arange(len(score))-p)*1.e6 > 250*rate
    gap = float(score[p]-score[other].max())
    if abs(p-reach)*1.e6 > 35*rate or gap < .004 or score[p] < .08:
        return
    return dict(window_ms=ms, lag=p-reach, peak_hz=peak, gain=gain, concentration=concentration,
                margin=gap, slope=slope, correlation=float(score[p]))


def partial_onset(x, y, t, rate):
    """Call only for stable, measured onsets. Check both raw and differentiated attacks."""
    if t < round(.030*rate) or t+round(.060*rate) > min(len(x), len(y)):
        return
    end = t+round(.015*rate)
    if np.max(abs(y[t:end])) < .0001 or np.max(abs(x[t:end])) < .003:
        return
    before = x[t-round(.016*rate):t-round(.001*rate)].astype(float)
    after = x[t:end].astype(float)
    if (np.mean(after**2) < 3.*max(1.e-14, np.mean(before**2))
            and np.mean(np.diff(after, axis=0)**2) < 3.*max(1.e-14, np.mean(np.diff(before, axis=0)**2))):
        return
    for slope in (False, True):
        matches = []
        for ms in (16, 31, 8):
            proof = _partial_window(x, y, t, rate, ms, slope)
            if proof:
                matches.append(proof)
        for p, q in combinations(matches, 2):
            if (abs(p["lag"]-q["lag"])*1.e6 <= 35*rate
                    and abs(p["peak_hz"]-q["peak_hz"]) <= 90):
                return dict(method="partial_onset", matches=[p,q])
