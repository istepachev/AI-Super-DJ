"""Locate the low, pitch-falling part of long kicks without moving a cue.

A soft kick can keep gaining energy for tens of milliseconds. A rule
requiring its first 5 ms to be louder than the next 20 ms will miss it.
The observations here describe the oscillation, not its exact onset.
"""

from numbers import Integral

import numpy as np
from scipy.signal import butter, correlate, sosfiltfilt

from .review_percussion import _check_inputs


def _locate(layer, first, last, rate):
    """A contrast peak nominates a search region only, not an onset."""
    w = round(.013*rate)
    step = max(1, round(rate*.0005))
    phase = (first+step-1)//step*step
    ticks = np.arange(phase, last, step)
    x = layer[phase-2*w:last+9*w].astype(float)
    h = ticks-phase+2*w
    s = np.r_[0., np.cumsum(np.mean(x*x, axis=1))]/w
    before = (s[h]-s[h-2*w])*.5
    start = s[h+w]-s[h]
    later = (s[h+4*w]-s[h+w])/3
    tail = (s[h+8*w]-s[h+4*w])*.25
    body = np.minimum(later, 4*tail)
    # Require a quiet preceding interval as well as a sustained rise.
    # A very short treble click over a stationary bass is not enough.
    valid = ((body >= np.maximum(10**(-4.2), 16*before)) &
             (start >= np.maximum(5*before, .035*body)))
    if not valid.any():
        return None
    ratio = np.sqrt(np.maximum(0., start)*np.maximum(0., body))
    weights = np.where(valid, ratio**.6/(before/(ratio+1.e-12)+.002), 0.)
    j = int(np.argmax(weights))
    if np.any((weights > weights[j]*.45) & (abs(ticks-ticks[j]) > .021*rate)):
        return None
    return int(ticks[j])


def _pitch(y, h, rate):
    """Require several falling cycles. Reject flat periodic tones."""
    crossings = np.flatnonzero(np.diff(np.signbit(y[h:h+round(.128*rate)])))+h+1
    level = np.max(abs(y[h:h+round(.110*rate)]))
    valid = []
    for left, right in zip(crossings, crossings[1:]):
        duration = right-left
        if (rate/410 < duration < rate/56 and
                np.max(abs(y[left:right])) >= level*.14):
            valid.append(((left+right)*.5-h, rate/(2*duration)))
    a = [hz for centre,hz in valid if .004*rate <= centre <= .046*rate]
    b = [hz for centre,hz in valid if .067*rate <= centre <= .125*rate]
    if len(a) < 3 or len(b) < 3:
        return
    first, last = float(np.median(a)), float(np.median(b))
    if 33 <= last <= 119 and 55 <= first <= 185 and first >= 1.23*last:
        return round(first, 2), round(last, 2)


def _phase(raw, drum, h, rate, begin, end):
    """Look on both sides of zero for a unique correlation maximum."""
    radius = round(.040*rate)
    start, stop = h+round(begin*rate), h+round(end*rate)
    a = raw[start-radius:stop+radius]
    b = drum[start:stop]
    power = np.r_[0., np.cumsum(a*a)]
    magnitudes = np.maximum(0., power[len(b):]-power[:-len(b)])
    scores = correlate(a, b, mode='valid', method='fft')
    scores /= np.sqrt(magnitudes*(b@b)+1.e-20)
    best = int(np.argmax(scores))
    other = scores[np.abs(np.arange(len(scores))-best) > .006*rate]
    return best-radius, float(scores[best]), float(scores[best]-other.max()), scores


def _inspect(x, y, frame, rate, filt):
    h = round(.105*rate)
    end = frame+round(.211*rate)
    tape = np.stack([x[frame-h:end], y[frame-h:end]]).astype(float)
    rms = np.mean(tape[1,h:h+round(.110*rate)]**2, axis=0)
    # One common spatial projection. Do not cancel an antiphase kick.
    if np.mean(tape[1,h:h+round(.110*rate)].mean(axis=1)**2) > .35*rms.mean():
        tape = tape.mean(axis=2)
    else:
        tape = tape[:, :, int(np.argmax(rms))]
    raw, drum = sosfiltfilt(filt, tape, axis=1)
    w = round(.025*rate)
    prior = np.mean(drum[h-w:h]**2)
    steady = np.mean(drum[h+w:h+4*w]**2)
    if steady < max(.000024, 12*prior):
        return
    pitch = _pitch(drum, h, rate)
    if pitch is None:
        return
    views = [_phase(raw, drum, h, rate, *span)
             for span in ((-.005, .135), (.002, .081), (.038, .131))]
    # A nearly sinusoidal tail can have a competitor one cycle away.
    # Look for a *common* rival delay over all three observation windows.
    # All individual optima must still agree with the source.
    gaps = np.stack([peak-scores for _, peak, _, scores in views])
    other = abs(np.arange(gaps.shape[1])-gaps.shape[1]//2) > .006*rate
    joint = float(gaps[:,other].max(axis=0).min())
    return dict(frequencies_hz=pitch, joint_margin=round(joint, 6), delays=[p[0] for p in views],
                min_correlation=round(min(p[1] for p in views), 6),
                min_margin=round(min(p[2] for p in views), 6),
                energy_db=round(float(10*np.log10(steady)), 2),
                contrast_db=round(float(10*np.log10(steady/max(prior, 1.e-12))), 2))


def inspect_bodies(source, drums, ticks, rate, *, drum_start=0, mask=None):
    """Cross-check actual low-frequency pulses, never use the clock as evidence."""
    q = _check_inputs(source, ticks, rate, fast=True)
    if (not isinstance(drum_start, Integral) or drum_start < 0 or
            drum_start+len(drums) > len(source) or drums.ndim != 2 or
            drums.shape[1] != 2 or drums.dtype.kind != 'f' or not np.isfinite(drums).all()):
        raise ValueError("Invalid percussion signal")
    if mask is None:
        mask = np.ones(len(q), bool)
    if np.shape(mask) != q.shape or np.asarray(mask).dtype.kind != 'b':
        raise ValueError("Invalid body mask")
    origin = int(drum_start)
    x, g = source[origin:origin+len(drums)], q-origin
    filt = butter(3, (29, 152), fs=rate, btype='bandpass', output='sos')
    seen = []
    diff = np.diff(g)
    for i in np.flatnonzero(mask):
        width = min(round(.068*rate), (min(diff[max(i-1, 0):i+1])-1)//2)
        first, last = int(g[i]-width), int(g[i]+width)
        if first < .106*rate or last+.212*rate > len(drums):
            continue
        at = _locate(drums, first, last, rate)
        if at is None:
            continue
        detail = _inspect(x, drums, at, rate, filt)
        if detail is not None:
            delay = max(map(abs, detail["delays"]))
            verified = (detail["min_correlation"] >= .78 and
                        detail["min_margin"] >= .08 and delay*1000000 <= 250*rate)
            detail['joint_phase'] = (detail['joint_margin'] >= .08 and
                                     detail['min_correlation'] >= .95 and
                                     delay*1000000 <= 125*rate)
            seen.append(dict(slot=int(i), region=at+origin, corroborated=verified, **detail))
    return seen
