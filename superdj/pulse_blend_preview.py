"""A source-only stress test for a pair of excerpts.

Treat the other deck as a competitor at half and equal RMS, before gain
automation. No audio leaves this module. The score is a listening priority,
never a veto or a substitute for checking the actual two-deck render.
"""
from __future__ import annotations

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft

from .derived_audio import derived_scope
from .kick_grid import attack_band, attack_events


@derived_scope()
def fingerprint_excerpt(pcm, rate, boundaries, *, with_bass=False):
    """Extract 100–1400 Hz patches, optionally 35–180 Hz at the same fronts."""
    if type(with_bass) is not bool:
        raise ValueError("Invalid passband request")
    x = np.asarray(pcm)
    t = np.asarray(boundaries)
    if (type(rate) is not int or not 16000 <= rate <= 192000 or x.ndim != 2
            or x.shape[1] != 2 or x.dtype.kind != "f" or not np.isfinite(x).all()
            or t.ndim != 1 or t.dtype.kind not in "iuf" or not 2 <= len(t) <= 257
            or not np.isfinite(t).all() or t[0] < 0 or t[-1] > len(x)/rate + .5/rate
            or np.any(np.diff(t.astype(float)) < .2)):
        raise ValueError("Invalid source or quarter boundaries")
    lo, hi = np.rint(t[[0, -1]]*rate).astype(int)
    if hi > len(x):
        raise ValueError("Incomplete final interval")
    mids = t[1:-1]
    if not len(mids):
        empty = np.zeros((0, 1016)), np.zeros(0, bool)
        return (*empty, np.zeros((0, 1016))) if with_bass else empty
    events = attack_events(x, rate, mids, search_seconds=.08, attack_band_hz=(100, 1400))
    if len(events) != len(mids) or any(row["index"] != i for i, row in enumerate(events)):
        raise ValueError("Missing or reordered interior observations")
    eligible = np.array([row["eligible"] for row in events], dtype=bool)
    # A missing front still supplies the competing audio at the nominal
    # position. It is never counted as a detection on its own side.
    seconds = np.where(eligible, [row["time"] for row in events], mids)
    origin = np.rint(seconds*8000).astype(int)
    indices = origin[:, None] + np.arange(-376, 640)
    signal = attack_band(x, rate, (100, 1400))
    if indices.min() < 0 or indices.max() >= len(signal):
        raise ValueError("Insufficient source context")
    rms = np.mean(x[lo:hi]**2, dtype=float)**.5
    primary = (signal/max(rms, .00001))[indices]
    if with_bass:
        bass = attack_band(x, rate, (35, 180))
        return primary, eligible, (bass/max(rms, .00001))[indices]
    return primary, eligible


def _measure(own, other, *, minimum=.65):
    """Search ±35 ms for the 57 ms centre patch at all three levels.

    Compute correlations with linear combinations using dot products
    and local powers. No time stretch, gain schedule or master required.
    """
    windows = np.stack((own, other), axis=1).astype(float)
    frames = 456
    template = windows[:, 0, 280:736]
    energy = np.sum(template**2, axis=1, keepdims=True)
    size = next_fast_len(1016)
    cross = irfft(rfft(windows, size, axis=2) *
                  np.conj(rfft(template, size, axis=1))[:, None, :],
                  size, axis=2)[:, :, :561]

    def power(x):
        cumulative = np.cumsum(np.pad(x, ((0, 0), (1, 0))), axis=1)
        return cumulative[:, frames:] - cumulative[:, :-frames]

    aa = power(windows[:, 0]**2)
    bb = power(windows[:, 1]**2)
    ab = power(windows[:, 0]*windows[:, 1])
    for ratio in (0., .5, 1.):
        total = aa + 2*ratio*ab + ratio**2*bb
        corr = (cross[:, 0] + ratio*cross[:, 1])/np.sqrt(np.maximum(1.e-30, total*energy))
        corr[(total < 1.e-12) | (energy < 1.e-12)] = 0.
        corr = corr.clip(-1, 1)
        k = corr.argmax(axis=1)
        high = corr[np.arange(len(k)), k]
        # At 8 kHz, exactly 24 frames are still within the 3 ms bound.
        competitor = np.where(abs(np.arange(561)[None, :] - k[:, None]) > 24,
                              corr, -1.).max(axis=1)
        valid = (high >= minimum) & ((high - competitor) >= .02) & (k > 2) & (k < 558)
        yield k - 280, valid


def _rank(observed, isolated, half, equal, late):
    if min(observed, isolated) < 8:
        return "small"
    if 2*half <= observed and 4*equal <= observed:
        return "mask"
    if late >= 3 and 10*late >= isolated:
        return "lag"
    return "none"


def _side(own, eligible, other):
    def numbers(mask):
        return (np.flatnonzero(mask) + 1).tolist()

    baseline, weak, strong = _measure(own, other)
    native = eligible & baseline[1]

    def view(result):
        delay, unique = result
        kept = native & unique
        late = kept & (abs(delay) > 24)
        return dict(on_time=numbers(kept & ~late), lost=numbers(native & ~unique),
                    shifted=[dict(beat=int(i+1), delay_us=int(delay[i])*125)
                             for i in np.flatnonzero(late)])

    half = view(weak)
    equal = view(strong)
    risk = _rank(int(eligible.sum()), int(native.sum()), len(half["on_time"]),
                 len(equal["on_time"]), len(equal["shifted"]))
    return dict(signal=risk, review_masking=risk == "mask",
                observations=numbers(eligible), distinct=numbers(native),
                half=half, equal=equal)


def _paired_bass(x, y, valid_x, valid_y):
    from .attack_competition import bass_rows, bass_stress
    eligible = valid_x & valid_y
    # The two half-level scenarios have different sums. Only the equal
    # level has a shared waveform in both directions.
    ax, half_x, mix_x = _measure(x, y, minimum=.90)
    ay, half_y, mix_y = _measure(y, x, minimum=.90)
    native = eligible & ax[1] & ay[1]
    measured = native & mix_x[1] & mix_y[1]
    tail, head = mix_x[0], mix_y[0]
    on_time = measured & (abs(tail) <= 24) & (abs(head) <= 24)
    split = on_time & (abs(head - tail) > 24)
    return dict(band_hz=[35, 180], minimum_correlation=.90,
                stress=bass_stress(bass_rows(valid_x, (ax, half_x, mix_x)),
                                   bass_rows(valid_y, (ay, half_y, mix_y))),
                distinct=(np.flatnonzero(native)+1).tolist(),
                matched=(np.flatnonzero(measured)+1).tolist(),
                both_on_time=(np.flatnonzero(on_time)+1).tolist(),
                review_pair=bool(split.any()),
                split=[dict(beat=int(i+1), tail_us=int(tail[i])*125,
                            head_us=int(head[i])*125, head_minus_tail_us=int(head[i]-tail[i])*125)
                       for i in np.flatnonzero(split)])


def compare_excerpts(outgoing, incoming):
    """Compare corresponding fronts. Positions start at 1 after the boundary 0."""
    if len(outgoing) != len(incoming) or len(outgoing) not in (2, 3):
        raise ValueError("Incompatible front observations")
    x, valid_x = outgoing[:2]
    y, valid_y = incoming[:2]
    if (x.ndim != 2 or x.shape[1] != 1016 or x.shape != y.shape or len(x) > 255
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or any(t.dtype.kind != "b" or t.shape != (len(x),) for t in (valid_x, valid_y))):
        raise ValueError("Incompatible front observations")
    result = dict(advisory_only=True, analysis_rate=8000, limit_us=3000,
                  band_hz=[100, 1400], tail=_side(x, valid_x, y), head=_side(y, valid_y, x))
    if len(outgoing) == 3:
        bx, by = outgoing[2], incoming[2]
        if any(z.shape != x.shape or not np.isfinite(z).all() for z in (bx, by)):
            raise ValueError("Incompatible bass observations")
        result["paired_bass"] = _paired_bass(bx, by, valid_x, valid_y)
    return result
