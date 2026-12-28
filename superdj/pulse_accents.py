"""Descriptive rhythm contrast on a supplied clock, before separation.

An active bass, pitched accompaniment or hi-hat can carry the pulse in a
break. A change of energy is neither a drum observation nor a time stamp.
Compare a cell with the spaces between divisions in the same quarter.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .pulse_clock import subdivision_guides


def _growth(audio, band, rate, locations, valid):
    """Use the same aperture and floor for each candidate and its controls."""
    low, high, ms = band
    width = round(rate * ms / 1000)
    filt = butter(3, (low, high), fs=rate, btype="bandpass", output="sos")
    out = np.zeros(valid.shape)
    # Bound filter memory even for long, high rate excerpts. Only real
    # context outside a measured interval is used to absorb edge transients.
    pad = round(rate * .10)
    indices = locations[valid]
    if not len(indices):
        return out
    scores = []
    for group in range(0, len(indices), 32):
        p = indices[group:group+32]
        left, right = int(p.min()) - width, int(p.max()) + width
        begin, end = max(0, left-pad), min(len(audio), right+pad)
        part = sosfiltfilt(filt, audio[begin:end], axis=0)
        power = np.mean(part**2, axis=1)
        cs = np.r_[0., np.cumsum(power, dtype=float)]
        q = p - begin
        before = (cs[q] - cs[q-width]) / width
        after = (cs[q+width] - cs[q]) / width
        db = 10*np.log10(1.e-13 + np.maximum(0., after))
        rise = db - 10*np.log10(1.e-13 + np.maximum(0., before))
        weight = np.clip((db+72)/20, 0., 1.)
        scores.extend(np.max(weight * np.clip(rise-2., 0., 19.), axis=1))
    out[valid] = scores
    return out


def accent_profile(audio, rate, quarter_frames, *, beats_per_bar):
    """Report source contrast at four positions per quarter, including zero.

    Positions in a bar are relative to the supplied first quarter. Incomplete
    context stays unknown. No empty cell is filled and no sample is moved.
    """
    x = np.asarray(audio)
    if (type(rate) is not int or not 16000 <= rate <= 192000
            or type(beats_per_bar) is not int or beats_per_bar not in (3, 4)
            or x.ndim != 2 or x.shape[1] != 2 or x.dtype.kind != "f"
            or not np.isfinite(x).all()):
        raise ValueError("Invalid source, rate or meter")
    frames = np.asarray(quarter_frames)
    if frames.ndim != 1 or not 2 <= len(frames) <= 257:
        raise ValueError("Unsupported quarter count")
    subdivision_guides(frames)
    frames = frames.astype(np.int64)
    steps = np.diff(frames)
    if frames[-1] > len(x) or steps.min() < .24*rate or steps.max() > 2*rate:
        raise ValueError("Invalid tempo or incomplete source interval")

    # Eight alternating zones of eleven samples each. Keep adjacent searches
    # disjoint. Only the even zones correspond to the proposed divisions.
    phase = 12*np.arange(8)[:, None] + np.arange(-5, 6)
    points = frames[:-1, None, None] + np.rint(
        steps[:, None, None]*phase/96).astype(np.int64)
    margin = round(.06*rate)
    valid = (points[:, :, 0] >= margin) & (points[:, :, -1] <= len(x)-margin)
    controls = valid[:, 1::2].sum(axis=1)
    available = valid[:, ::2] & (controls[:, None] >= 3)
    bands = ((26, 125, 24), (125, 320, 16), (320, 1400, 10),
             (1400, 4300, 5), (4300, min(14000, round(rate*.44)), 4))
    scores = np.stack([_growth(x, band, rate, points, valid) for band in bands], axis=-1)
    background = np.zeros_like(scores[:, :1])
    for k in np.flatnonzero(controls >= 3):
        background[k, 0] = np.median(scores[k, 1::2][valid[k, 1::2]], axis=0)
    contrasts = scores[:, ::2] - background
    rows = []
    for k in range(len(steps)):
        for j in range(4):
            value = contrasts[k, j] if available[k, j] else None
            rows.append(dict(slot=4*k+j, position=k % beats_per_bar + 1, subdivision=j,
                             control_count=int(controls[k]),
                             contrast=None if value is None else value.round(3).tolist(),
                             stronger=None if value is None else (value > 1.).tolist()))
    return dict(bands_hz=[list(b[:2]) for b in bands], cells=rows, advisory_only=True,
                scope="local accent contrast, never drum evidence or a rejection")
