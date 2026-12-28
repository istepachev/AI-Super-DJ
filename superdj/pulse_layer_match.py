"""Cross-check an absolute source reference against a separated stereo layer.

This tests presence and relative delay of the local waveform at a supplied
time. A positive match alone cannot establish that an onset occurs there or
that the separator assigned an instrument correctly.
"""
from numbers import Integral

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .pulse_contribution import _search, _strong


def _match(recording, template, at, rate, bass, shift):
    """Shift the recording with respect to a fixed template without wrapping."""
    radius = round(.023*rate)
    guard = round((.0025 if bass else .00065)*rate)
    spans = ((4, 25), (10, 52)) if bass else ((.4, 1.4), (1.25, 4), (3, 10))
    observations = []
    for before, after in spans:
        left, right = at-round(before*rate/1000), at+round(after*rate/1000)
        ref = template[left:right]
        view = recording[left-radius-shift:right+radius-shift]
        match = _search(view, ref, guard)
        if not _strong(match, .70, .10):
            return
        observations.append(dict(lag=match["position"]-radius, span_ms=[before, after],
                                 correlation=match["match"], margin=match["margin"]))
    return observations


def _support(tape, at, rate, bass):
    x, layer = tape
    width = round((.005 if bass else .0006)*rate)
    primary = x[at-width:at+width]
    component = layer[at-width:at+width]
    energies = [float(np.sum(y*y)) for y in (primary, component)]
    if min(energies) < primary.size*1.e-9:
        return
    relative = (energies[1]/energies[0])**.5
    local = float(np.sum(primary*component)/(energies[0]*energies[1])**.5)
    if not .08 <= relative <= 1.75 or local < .60:
        return

    forward = _match(layer, x, at, rate, bass, 0)
    if not forward:
        return
    reverse = _match(x, layer, at, rate, bass, 0)
    if not reverse:
        return
    delays = [t["lag"] for t in forward]+[-t["lag"] for t in reverse]
    # Check all estimates, including the distance to the asserted zero.
    if (max(0, *delays)-min(0, *delays))*1_000_000 > 50*rate:
        return
    trials = []
    for shift in (-.017, -.0005, .0005, .017):
        delta = round(shift*rate)
        changed = _match(layer, x, at, rate, bass, delta)
        if not changed:
            return
        measured = [q["lag"] for q in changed]
        if measured != [delta+q["lag"] for q in forward]:
            return
        trials.append(dict(shift=delta, observed=measured))
    return dict(local_correlation=local, relative_rms=relative, lags=delays,
                forward=forward, reverse=reverse, shifted=trials)


def match_layer(source, layer, frames, rate, *, bass=False):
    """Inspect corresponding frames in two synchronous stereo PCM arrays.

    Check signed stereo attack slopes by default. The separate bass mode
    measures low-frequency phase across a longer excerpt. Neither mode
    searches for a new timestamp. Preserve the supplied native sample rate.
    """
    if (not isinstance(rate, Integral) or not 16000 <= rate <= 192000 or
            type(bass) is not bool or not all(isinstance(s, np.ndarray)
            and s.ndim == 2 and s.shape[1] == 2 and s.dtype.kind == "f"
            and np.isfinite(s).all() for s in (source, layer)) or
            source.shape != layer.shape):
        raise ValueError("Expected synchronous finite floating-point stereo samples")
    try:
        positions = list(frames)
    except TypeError as exc:
        raise ValueError("Invalid source frames") from exc
    if any(not isinstance(p, Integral) or isinstance(p, bool) or
           not 0 <= p < len(source) for p in positions):
        raise ValueError("Invalid source frames")
    rate = int(rate)
    width = round(rate*.15)
    changes = butter(4, (32, 400), btype="bandpass", fs=rate, output="sos") if bass else None
    data = {}
    for at in sorted(set(map(int, positions))):
        if at < width or at+width > len(source):
            continue
        tape = np.stack((source[at-width:at+width], layer[at-width:at+width])).astype(float)
        if bass:
            tape = sosfiltfilt(changes, tape, axis=1)
        else:
            tape = np.diff(tape, axis=1, prepend=0.)
        hit = _support(tape, width, rate, bass)
        if hit:
            data[at] = hit
    return dict(matches=data, examined=len(set(positions)), advisory_only=True,
                component="bass_phase" if bass else "slope")
