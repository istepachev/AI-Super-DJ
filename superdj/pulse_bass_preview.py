"""Source-only forecast of bass continuity across an automatic handoff.

Project power, not pressure or a new signal. Phase, stretching, EQ leakage,
mastering and actual audibility still need an independent rendered check.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from .mixing import envelopes


def _clock(ticks, rate):
    p = np.asarray(ticks)
    if (type(rate) is not int or not 16000 <= rate <= 192000 or p.ndim != 1
            or not 2 <= p.size <= 257 or p.dtype.kind not in 'iu'
            or p[0] < 0 or np.max(p) > 2**52):
        raise ValueError("Invalid clock for a bass preview")
    delta = np.diff(p.astype(np.int64))
    if np.min(delta) < .20*rate or np.max(delta) > 2*rate:
        raise ValueError("Unsupported quarter length")
    return p.astype(np.int64)


def bass_profile(pcm, rate, boundaries):
    """Cumulative stereo energy in the same 35-180 Hz band as the late check."""
    x = np.asarray(pcm)
    q = _clock(boundaries, rate)
    if (x.ndim != 2 or x.shape[1] != 2 or x.dtype.kind != 'f'
            or q[-1] > len(x) or not np.isfinite(x).all()):
        raise ValueError("Expected finite stereo audio spanning all quarters")
    step = rate//2000
    cut = butter(3, (35, 180), btype='bandpass', fs=rate/step, output='sos')
    bass = sosfiltfilt(cut, resample_poly(x.astype(np.float64), 1, step, axis=0), axis=0)
    power = np.mean(bass*bass, axis=1)
    curve = np.r_[0., np.cumsum(power, dtype=np.float64)]
    if not np.isfinite(curve).all():
        raise ValueError("Nonfinite bass energy")
    return rate, q, curve


def _blocks(profile, rate, q, timeline):
    native, source, energy = profile
    source = _clock(source, native)
    energy = np.asarray(energy)
    if (native != rate or len(source) != len(q) or energy.ndim != 1
            or len(energy)-1 < source[-1]/(rate//2000) or not np.isfinite(energy).all()
            or energy[0] != 0 or np.any(np.diff(energy) < 0)):
        raise ValueError("Incompatible source and target clocks")
    positions = np.interp(timeline, q, source)/(rate//2000)
    values = np.interp(positions, np.arange(len(energy)), energy)
    return np.diff(values)/np.diff(positions)


def _spans(mask, step):
    points = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [[int(i)*step, int(j)*step] for i, j in points.reshape(-1, 2)]


def bass_preview(outgoing, incoming, rate, target_quarter_frames, *,
                 style='default', level_db=(0., 0.), handoff=None, compare_meter=None):
    """Check scheduled quarter boundaries, retaining only complete 500 ms bins."""
    clock = _clock(target_quarter_frames, rate)
    q = clock-clock[0]
    if compare_meter is not None and (type(compare_meter) is not int or compare_meter not in (3, 4)):
        raise ValueError("Comparing bass transfers requires a common 3/4 or 4/4 meter")
    if style not in ("zhilin", "default"):
        raise ValueError("Unsupported handoff style")
    if (handoff is not None and (not isinstance(handoff, (list, tuple)) or len(handoff) != 2
            or any(type(t) not in (int, float) or not np.isfinite(t) for t in handoff)
            or not 0 <= handoff[0] < handoff[1] <= len(q)-1)):
        raise ValueError("Unsupported bass handoff window")
    levels = np.asarray(level_db)
    if (levels.shape != (2,) or levels.dtype.kind not in 'iuf'
            or not np.isfinite(levels).all() or np.max(np.abs(levels.astype(float))) > 60):
        raise ValueError("Invalid pair of levels")
    gain = 10.**(levels.astype(float)/10.)
    count = int(q[-1]//round(rate*.5))
    result = dict(advisory_only=True, analysis="35-180 Hz", style=style,
                  start_frame=int(clock[0]), step_frames=round(rate*.5), rate=rate,
                  phase_known=False, bins=count, gain_db=levels.astype(float).tolist())
    if not count:
        for deck in (outgoing, incoming):
            _blocks(deck, rate, q, q)
        return dict(result, status="too_short", spans=[], check=False, optimistic_spans=[],
                    longest_seconds=0.)
    size = 25
    timeline = np.linspace(0., count*round(rate*.5), size*count+1)
    phase = np.interp((timeline[:-1]+timeline[1:])*.5, q, np.linspace(0., 1., len(q)))
    left = gain[0]*_blocks(outgoing, rate, q, timeline)
    right = gain[1]*_blocks(incoming, rate, q, timeline)
    step = round(rate*.5)/rate
    beats = len(q)-1
    if style == "zhilin":
        from .zhilin import reference_profile
        profile = reference_profile()
    else:
        profile = None

    def project(span, offsets):
        params = {} if span is None else dict(handoff_windows={"bass": span})
        routes, report = envelopes(len(phase)+2, beats, beat_phase=np.r_[0., phase, 1.],
                                   style=style, profile=profile, **params)
        trials = []
        for delta in offsets:
            other = right*10.**(delta/10.)
            bands = _loss(left, other, routes, count, size, step)
            trials.append(dict(bands, incoming_change_db=delta))
        return report["bass_handoff_fraction"], trials

    offsets = (0,) if compare_meter is None else (0, -3, 3)
    fraction, baseline = project(handoff, offsets)
    out = dict(result, status="projected", bass_handoff_fraction=fraction,
               **{k: v for k, v in baseline[0].items() if k != "incoming_change_db"})
    if compare_meter is not None:
        span = [float(f)*beats for f in fraction]
        out["comparison"] = _compare(project, offsets, span, baseline, beats, compare_meter)
    return out


def _loss(left, right, routes, count, size, step):
    a = left*routes['bass_out'][1:-1, 0]**2
    b = right*routes['bass_in'][1:-1, 0]**2

    def mean(z):
        return z.reshape(count, size).mean(axis=1)

    avail = np.maximum(mean(left), mean(right))
    expected = mean(a+b)
    optimistic = mean((np.sqrt(a)+np.sqrt(b))**2)
    mid = (np.arange(count)+.5)/count
    active = (avail > max(np.quantile(avail, .75)*.05, 1.e-10)) & (mid > .25) & (mid < .9)
    spans = _spans(active & (expected < avail*10.**(-18/10)), step)
    upper = _spans(active & (optimistic < avail*10.**(-18/10)), step)
    longest = max((j-i for i, j in spans), default=0.)
    return dict(check=round(longest/step) >= 4, spans=spans,
                longest_seconds=longest, optimistic_spans=upper)


def _compare(project, offsets, span, baseline, beats, meter):
    """Suggest the closest bar shift worth auditioning. Never alter the mix."""
    def seconds(trial):
        return sum(j-i for i, j in trial["spans"])

    flags = sum(row["check"] for row in baseline)
    result = dict(status="consistent" if flags == len(offsets) else "sensitive" if flags else "clear",
                  meter=meter, trials=baseline, evaluated=0, suggestion=None, advisory_only=True)
    if not flags:
        return result
    for distance in range(1, 9):
        choices = []
        for bars in (-distance, distance):
            candidate = [p+bars*meter for p in span]
            if (candidate[0] < 0 or candidate[1] > beats
                    or not .25*beats <= sum(candidate)*.5 <= .75*beats):
                continue
            _, tests = project(candidate, offsets)
            result["evaluated"] += 1
            if any(new["check"] or new["longest_seconds"] > old["longest_seconds"]
                   or seconds(new) > seconds(old) for old, new in zip(baseline, tests)):
                continue
            choices.append(dict(shift_bars=bars, handoff=candidate, trials=tests,
                                route="custom_smooth_bass"))
        if choices:
            result["suggestion"] = min(choices, key=lambda x: (
                max(t["longest_seconds"] for t in x["trials"]),
                sum(seconds(t) for t in x["trials"])))
            break
    return result
