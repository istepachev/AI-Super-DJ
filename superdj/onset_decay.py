"""Identify a percussive, tonal decay across two independent stereo fits.

The cell selects a search interval. Neither its centre nor a previous time
is allowed to seed the oscillator. A confident energy change alone may be
a sustained note. Look for an isolated body and a measured return to the
background before comparing any times.
"""
from __future__ import annotations

import numpy as np

from . import onset_spatial as power
from .pulse_spectral import difference_fit, stereo_fit


def _envelope(x, at, angle, rate):
    axis = np.asarray([np.cos(angle), np.sin(angle)])

    def mean_square(left, right):
        values = x[at+round(left*.001*rate):at+round(right*.001*rate)]@axis
        return float(np.mean(values**2))

    before = mean_square(-18., -3.)
    body = mean_square(0., 10.)
    late = mean_square(20., 35.)
    end = mean_square(40., 55.)
    if body >= 4.*max(before, late, end, 1.e-10):
        return dict(before=before, body=body, late=late, end=end)


def _locate(x, start, stop, prior, rate, shift):
    peak = power._group(power._scan(x, start, stop, rate, shift), rate)
    if not peak or peak["rival"]*3 > peak["score"]:
        return
    seed = peak["seed"]
    if prior is not None and abs(seed-prior)*4000 <= rate:
        return
    spectrum = power._spectrum(x, peak, rate)
    hz = [v["hz"] for v in spectrum]
    if (not 30 < min(hz) <= max(hz) <= 2200 or max(hz)-min(hz) > 50
            or min(v["concentration"] for v in spectrum) < .60
            or min(v["increase"] for v in spectrum) < 3.5):
        return
    if not _envelope(x, seed, peak["axis"], rate):
        return
    # Fit on each side of the rise, in addition to the initial hypothesis.
    step = round(.0005*rate)
    views, times = [], []
    for dx in (0, -step, step):
        time = difference_fit(x, seed+dx, rate, hz[1])
        if not time or time["residual"] > .15:
            return
        times.extend([time["first"], time["frame"]])
        if (max(times)-min(times))*4000 > rate:
            return
        spectral = stereo_fit(x, seed+dx, rate)
        if not spectral or spectral["residual"] > .80 or spectral["sensitivity_us"] > 125:
            return
        times.append(spectral["frame"])
        if (max(times)-min(times))*4000 > rate:
            return
        views.append(dict(shift=dx, temporal=time, spectral=spectral))
    if not all(start <= n < stop for n in times):
        return
    return dict(seed=peak, trials=times, spectra=spectrum, views=views)


def decay_contact(x, guide, width, prior, rate):
    """Offer one source-only observation. This is not a classification."""
    if (not isinstance(x, np.ndarray) or x.ndim != 2 or x.shape[1] != 2
            or x.dtype.kind != "f" or not 32000 <= rate <= 96000
            or width < .04*rate or prior is not None and 2*abs(prior-guide) >= width):
        return
    half = (width-1)//2
    start, stop = guide-half, guide+half+1
    margin = round(.060*rate)
    if start < margin or stop+margin > len(x):
        return
    piece = x[start-margin:stop+margin]
    if not np.isfinite(piece).all() or np.max(abs(piece)) >= 1.:
        return
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            left = _locate(x, start, stop, prior, rate, 0)
            if not left:
                return
            right = _locate(x, start, stop, prior, rate, round(.000125*rate)//2)
            if not right:
                return
            times = left["trials"]+right["trials"]
            frame = sorted(times)[len(times)//2]
            if ((max(times)-min(times))*4000 > rate
                    or prior is not None and abs(frame-prior)*4000 <= rate):
                return
            levels = [_envelope(x, frame, v["seed"]["axis"], rate) for v in (left, right)]
            if all(levels):
                return dict(method="tonal_decay", frame=frame, trials=times,
                            scans=[left, right], levels=levels, advisory_only=True)
    except (np.linalg.LinAlgError, FloatingPointError):
        return
