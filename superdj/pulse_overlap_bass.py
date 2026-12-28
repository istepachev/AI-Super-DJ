"""Confirm a second bass instrument under the tail of a first stroke.

Project away the dominant direction of the previous stereo signal. An
increase in residual power seeds a *separate* search in each recording.
Only the original mix supplies a time. The drum view is often smoothed
at the front, so check its actual signed waveform after that front.
"""

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .pulse_spectral import _axis_fit, _carrier, _report, _starting_point
from .pulse_tonal_edge import _clock


def _seed(z, t, rate):
    pre, post = round(.0055*rate), round(.005*rate)
    width = round(.021*rate)
    if t < 2 or t+width+post+2 > len(z):
        return
    raw = z[t:t+width+post+2].astype(float)
    smooth = sosfiltfilt(butter(3, 410, fs=rate, output="sos"), raw, axis=0)
    grid = np.arange(pre, width, max(1, round(.00025*rate)))
    cov = np.zeros((len(raw)+1, 2, 2))
    np.cumsum(smooth[:, :, None]*smooth[:, None, :], axis=0, out=cov[1:])
    prev = (cov[grid]-cov[grid-pre])/pre
    curr = (cov[grid+post]-cov[grid])/post
    p, axes = np.linalg.eigh(prev)
    q = axes[:, :, 0]
    power = np.einsum("ni,nij,nj->n", q, curr, q)
    ratio = power/np.maximum(np.maximum(p[:, 0], p[:, 1]*.0003), .0000005)
    score = np.where((p[:, 1] >= .00001) & (p[:, 1] > 18*p[:, 0]) & (power >= .000015), ratio, 0)
    j = int(np.argmax(score))
    if score[j] >= 32:
        return int(grid[j]+t), float(score[j]), q[j]


def _edge(z, at, rate, hist, size, bass=False):
    left, right = round(rate*hist), round(rate*size)
    grid = np.arange(-left, right)
    if at < left or at+right > len(z):
        return
    s = z[at+grid].astype(float)
    background = s[:left-round(.0004*rate)]
    if bass:
        background = sosfiltfilt(butter(3, 350, fs=rate, output="sos"), background, axis=0)
    _, axes = np.linalg.eigh(background.T@background)
    mask = grid >= -.0035*rate
    p = s[mask]@axes[:, 0]
    u = grid[mask]*1000./rate
    old = np.mean(p[u < -.4]**2)
    now = np.mean(p[u > .1]**2)
    gain = now/max(old, 1.e-10)
    if gain < 6 or now < 1.e-6:
        return
    p /= np.sqrt(now)
    seed = _starting_point(u, p, 120.)
    if not seed or seed[0] > .7:
        return
    first = _axis_fit(u, p, *seed[1:])
    fit = _axis_fit(u, p, first.x, seed[2], .97)
    err = np.sqrt(np.mean((p-_carrier(u, fit.x, 1., False))**2))
    h = _report(first, fit, at, rate, err)
    hz = float(fit.x[2]*1000./(2*np.pi))
    if (h and h["residual"] <= .32 and abs(h["first"]-h["frame"])*1.e6 <= 150*rate
            and h["rise_ms"] < 4.):
        return dict(h, hz=hz, gain=float(gain))


def _delay(x, y, t, rate, axis, duration):
    n = round(rate*duration)
    r = round(.002*rate)
    left = x[t:t+n]@axis
    right = y[t-r:t+r+n]@axis
    power = np.r_[0., np.cumsum(right**2)]
    norm = np.sqrt(np.maximum(1.e-16, (left@left)*(power[n:]-power[:-n])))
    scores = np.correlate(right, left, "valid")/norm
    lag = int(scores.argmax())-r
    if scores[r] >= .94 and abs(lag)*1.e6 <= 100*rate:
        return dict(duration_ms=duration*1000., lag=lag, correlation=float(scores[r]))


def separate_bass(x, y, t, rate):
    original = _seed(x, t, rate)
    if not original:
        return
    layer = _seed(y, t, rate)
    if not layer or abs(original[0]-layer[0]) > .001*rate or abs(original[2]@layer[2]) < .995:
        return
    tests = []
    for shift, span, duration, low in ((0., .006, .014, False), (-.0015, .010, .014, True),
                                        (.0015, .007, .016, False)):
        at = original[0]+round(shift*rate)
        for _ in range(3):
            result = _edge(x, at, rate, span, duration, low)
            if not result:
                return
            delta = abs(result["frame"]-at)
            at = result["frame"]
        if delta*1.e6 > 125*rate or not 50 <= result["hz"] <= 250:
            return
        tests.append(result)
    trials = [r["frame"] for r in tests]
    hz = [r["hz"] for r in tests]
    front = sorted(trials)[1]
    # A 5 ms power average may lead the physical edge by half its support.
    if ((max(trials)-min(trials))*1.e6 > 125*rate or max(hz) > 1.18*min(hz)
            or abs(front-original[0]) > .0025*rate or abs(front-layer[0]) > .0025*rate
            or front-t < .004*rate or front < .035*rate or front+.070*rate > len(y)):
        return
    delays = [_delay(x, y, front, rate, original[2], ms) for ms in (.008, .016)]
    if not all(delays):
        return
    scene = _clock(x, y, front, rate, float(np.median(hz)))
    if scene:
        return front, trials, dict(method="secondary_bass", source=tests, delays=delays,
                                   gains=[original[1], layer[1]], scene_delay=scene)
