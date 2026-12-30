"""Search a whole subdivision for a distinct, downward-pitched attack.

Locate energy changes in the stereo field before fitting an oscillator.
The earlier marker never enters either time fit. It is used only to protect
a nearby attack and to avoid turning the absence of sound into a pulse.
"""
from __future__ import annotations

import numpy as np
from scipy import fft
from scipy.signal import find_peaks

from .onset_sweep_model import projected, spatial


def _scan(x, start, stop, rate, shift):
    """Generalized eigenvectors of the preceding and following stereo power."""
    padding = round(.032*rate)
    piece = x[start-padding:stop+padding].astype(float)
    a = np.column_stack((piece[:, 0]**2, piece[:, 1]**2, piece[:, 0]*piece[:, 1]))
    sums = np.vstack((np.zeros((1, 3)), np.cumsum(a, axis=0)))
    hop = round(.000125*rate)
    ticks = np.arange(start+(shift-start) % hop, stop, hop)
    t = ticks-start+padding
    peaks = []
    for i, shape in enumerate(((15., 6., .12), (30., 14., .12), (21., 3., 0.))):
        left, right, gap = (round(dt*rate*.001) for dt in shape)
        l, r, b = ((sums[t-gap]-sums[t-left])/(left-gap)).T
        u, v, c = ((sums[t+right]-sums[t])/right).T
        eps = (l+r)*.0004+1.e-10
        l += eps
        r += eps
        det = l*r-b*b
        cross = r*u+l*v-2*b*c
        gain = (cross+np.sqrt(np.maximum(0, cross**2-4*det*(u*v-c*c))))/(2*det)
        angle = np.arctan2(2*(c-gain*b), u-v-gain*(l-r))*.5
        choices = find_peaks(gain, distance=round(.006*rate/hop))[0]
        choices = choices[gain[choices] >= 2]
        for rank, k in enumerate(choices[np.argsort(-gain[choices])[:3]]):
            if gain[k] >= 5:
                peaks.append((int(ticks[k]), float(gain[k]), float(angle[k]), i, rank))
    return peaks


def _group(peaks, rate):
    groups = []
    for peak in sorted(peaks, key=lambda p: -p[1]):
        group = next((items for items in groups if abs(items[0][0]-peak[0]) < .0035*rate), None)
        if group is None:
            groups.append([peak])
        elif all(p[3] != peak[3] for p in group):
            group.append(peak)

    def score(items):
        return sum(min(100., p[1])**.5*(1. if p[4] == 0 else .7) for p in items)

    if not groups:
        return
    groups.sort(key=score, reverse=True)
    top = groups[0]
    if len(top) < 2:
        return
    # A preceding beat can depress the gain of the next one. Reject a
    # second rise of at least 10 dB across two distinct windows even if
    # it would lose the comparison on the total energy score.
    if any(sum(p[1] >= 10. for p in group) >= 2 for group in groups[1:]):
        return
    rival = score(groups[1]) if len(groups) > 1 else 0.
    best = next((p for p in top if p[3] == 2), top[0])
    return dict(seed=best[0], axis=best[2], score=score(top), rival=rival,
                peaks=[list(v) for v in top])


def _spectrum(x, candidate, rate):
    n, angle = candidate["seed"], candidate["axis"]
    before = round(.0365*rate)
    y = x[n-before:n+round(.033*rate)].astype(float)@np.array([np.cos(angle), np.sin(angle)])
    y /= max(1.e-8, np.mean(y[:before-round(.005*rate)]**2)**.5)
    views = []
    for seconds in (.014, .022, .031):
        size = round(seconds*rate)
        wave = y[before:before+size]
        spectrum = abs(fft.rfft((wave-wave.mean())*np.hanning(size), n=round(rate*.1),
                                workers=1))**2
        k = int(spectrum.argmax())
        band = spectrum[max(0, k-9):k+10].sum()
        views.append(dict(hz=k*10, concentration=float(band/max(1.e-16, spectrum.sum())),
                          increase=float(np.mean(wave**2))))
    return views


def _measure(x, guide, width, prior, rate, shift):
    radius = min(width//2, round(.085*rate))
    start, stop = guide-radius+1, guide+radius
    if radius < rate*.010 or start < round(.043*rate) or stop+round(.036*rate) > len(x):
        return
    if not np.isfinite(x[start-round(.043*rate):stop+round(.036*rate)]).all():
        return
    seed = _group(_scan(x, start, stop, rate, shift), rate)
    # A second note with comparable support makes the assignment ambiguous.
    if not seed or 2*seed["rival"] > seed["score"]:
        return
    at = seed["seed"]
    if abs(at-prior) <= round(.001*rate):
        return
    spectra = _spectrum(x, seed, rate)
    if (max(v["concentration"] for v in spectra) < .55 or
            min(v["hz"] for v in spectra) > 240 or max(v["increase"] for v in spectra) < 4):
        return
    first, params = projected(x, at, seed["axis"], spectra[1]["hz"], rate)
    if (not first["converged"] or first["sensitivity_ms"] > .125 or
            first["noise"] > .45 or first["sweep_hz"] < 15 or
            not .005 < first["decay"] < .24 or abs(first["frame"]-prior) < rate*.003):
        return
    trial = []
    for ms, taps, pre in ((22, 2, .032), (26, 4, .041), (19, 1, .022)):
        view = spatial(x, at, rate, params, ms=ms, order=taps, pre=pre)
        if (not view or not view["converged"] or view["sensitivity_ms"] > .125 or not .005 < view["decay"] < .24 or
                view["sweep_hz"] < 15 or view["fraction"] >= .98 or
                view["raw_loss"] >= .90 or not 35 < view["initial_hz"] < 320 or
                not np.isfinite(view["condition"]) or view["condition"] > 1.e13):
            return
        trial.append(view)
    times = [v["frame"] for v in trial]
    frame = sorted(times)[1]
    times.append(first["frame"])
    if (not all(start <= n < stop for n in times) or abs(frame-prior) < rate*.003 or
            (max(times)-min(times))*4000 > rate or not np.isfinite(first["condition"]) or
            first["condition"] > 1.e13):
        return
    return dict(method="spatial_sweep", frame=frame, trials=times, seed=seed, spectra=spectra,
                projected=first, stereo=trial, advisory_only=True)


def spatial_sweep(x, guide, width, prior, rate):
    """Require a falling carrier to agree across the two scan lattices."""
    if (prior is None or not 32000 <= rate <= 96000 or 2*abs(prior-guide) >= width or
            x.ndim != 2 or x.shape[1] != 2):
        return
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            left = _measure(x, guide, width, prior, rate, 0)
            if not left:
                return
            right = _measure(x, guide, width, prior, rate, round(.000125*rate)//2)
            if not right:
                return
            times = left["trials"]+right["trials"]
            if (max(times)-min(times))*4000 <= rate:
                return dict(left, trials=times, alternative=right)
    except (np.linalg.LinAlgError, FloatingPointError):
        return
