"""Propose a variable search clock where the two cue endpoints disagree.

Only the near boundary is fixed. The other one may move to preserve the
requested number of beats. This module cannot approve a cue, count attacks,
or repair an already locked render. An alternate span needs its own audio
measurements and all original checks.
"""
from numbers import Integral

import numpy as np

from .pulse_clock import _positions, subdivision_guides


def _support(times, labels, tolerance):
    """Exactly one label near a guide. A duplicate is not corroboration."""
    first = np.searchsorted(labels, times-tolerance, side="left")
    last = np.searchsorted(labels, times+tolerance, side="right")
    ok = last-first == 1
    error = np.full(len(times), np.inf)
    error[ok] = np.abs(labels[first[ok]]-times[ok])
    return ok, error, first


def propose_bar_clock(beats, downbeats, quarter_frames, rate, *, role, beats_per_bar):
    """Walk locally observed spans, including half-bars and missing labels.

    Beat and downbeat metadata are often quantised on a 20 ms lattice.
    Hold interior beats out of the fit, check each third independently,
    and never use this lattice as a sample-accurate attack time. The
    caller must request a new measurement for the resulting source span.
    """
    if (not isinstance(rate, Integral) or not 16000 <= rate <= 192000
            or not isinstance(beats_per_bar, Integral) or beats_per_bar not in (3, 4)
            or role not in ("head", "tail")):
        raise ValueError("Invalid meter, rate or track role")
    subdivision_guides(quarter_frames)
    q = np.asarray(quarter_frames, dtype=np.int64)
    n, m = len(q)-1, int(beats_per_bar)
    if n % m or not 3*m <= n <= 256:
        raise ValueError("Need whole bars over a bounded interval")
    observed = _positions(beats)
    bars = _positions(downbeats)
    period = float(q[-1]-q[0])/(rate*n)
    if not .24 <= period <= 1.5:
        raise ValueError("Unsupported beat period")
    direction = 1 if role == "head" else -1
    original = q[::direction]/rate
    tol = min(.045, period*.12)
    matches = np.flatnonzero(np.abs(bars-original[0]) <= tol)
    if len(matches) != 1:
        raise ValueError("No unique observed anchor")
    j = int(matches[0])
    indices = [0]
    times = [original[0]]
    # Distances are relative to adjacent measured bars. Averaging over
    # both endpoints would force two missing beats back into the span.
    strides = (2, 4, 6, 8) if m == 4 else (3, 6)
    while indices[-1] < n:
        k = j+direction
        if k < 0 or k >= len(bars):
            raise ValueError("Unobserved terminal span")
        span = abs(bars[k]-bars[j])/period
        fits = [s for s in strides if abs(span-s) <= min(.70, s*.12)]
        if len(fits) != 1:
            raise ValueError("Ambiguous local bar length")
        indices.append(indices[-1]+fits[0])
        times.append(bars[k])
        j = k
    ticks = np.arange(n+1)
    model = np.interp(ticks, indices, times)
    supported, error, chosen = _support(model, observed, tol)
    interior = ~np.isin(ticks, indices)
    interior[-1] = False
    thirds = []
    for part in np.array_split(ticks[:-1], 3):
        separate = part[interior[part]]
        good = int(supported[separate].sum())
        if not len(separate) or good < .65*len(separate):
            raise ValueError("Inconsistent interior beat labels")
        thirds.append([good, len(separate)])
    ok = interior & supported
    if ok.sum() < .80*interior.sum():
        raise ValueError("Insufficient interior beat coverage")
    if indices[-1] != n:
        if not supported[-1]:
            raise ValueError("Unconfirmed terminal beat")
        model[-1] = observed[chosen[-1]]
    candidate = np.rint(model[::direction]*rate).astype(np.int64)
    if not np.array_equal(candidate[::direction][:1], q[::direction][:1]):
        raise ValueError("Boundary drift")
    if np.min(np.diff(subdivision_guides(candidate))) < .060*rate:
        raise ValueError("Clock too fast or ambiguous")
    previous, _, _ = _support(original, observed, tol)
    delta = candidate-q
    return dict(
        quarter_frames=candidate.tolist(), beats_per_bar=m, role=role,
        anchor_frame=int(q[::direction][0]),
        terminal_delta_frames=int(delta[::direction][-1]),
        maximum_guide_move_frames=int(np.max(np.abs(delta))),
        supported_interiors=int(ok.sum()), interior_count=int(interior.sum()),
        previous_supported_interiors=int((interior & previous).sum()),
        by_third=thirds[::direction], interior_median_seconds=float(np.median(error[ok])),
        strides=np.diff(indices)[::direction].tolist(),
        interior_terminal=bool(indices[-1] != n),
        purpose="search only, remeasure audio before changing any cue",
    )


def context_bar_clock(beats, downbeats, quarter_frames, rate, *, role, beats_per_bar,
                      allow_nearby=False):
    """Propose full observations around short extracts, then trim by count.

    If explicitly requested, a missing anchor can be replaced for a
    *different* diagnostic window by the closest inward downbeat. Never
    pad a short performance with invented bars. No extrapolated point
    is used as a measured boundary or as a new timing observation.
    """
    if (not isinstance(rate, Integral) or not 16000 <= rate <= 192000
            or not isinstance(beats_per_bar, Integral) or beats_per_bar not in (3,4)
            or role not in ("head", "tail") or type(allow_nearby) is not bool):
        raise ValueError("Invalid request for bar context")
    m = int(beats_per_bar)
    subdivision_guides(quarter_frames)
    q = np.array(quarter_frames, dtype=np.int64)
    n = len(q)-1
    if n % m or n > 256:
        raise ValueError("Expected a bounded whole-bar source interval")
    step = float(q[-1]-q[0])/n
    if not .24 <= step/rate <= 1.5:
        raise ValueError("Unsupported beat period")
    tol = min(.045, .12*step/rate)
    down = _positions(downbeats)
    marks = _positions(beats)
    direction = 1 if role == "head" else -1
    origin = int(q[::direction][0])
    shift = 0
    near = down[np.abs(down-origin/rate) <= tol]
    if len(near) > 1:
        raise ValueError("Ambiguous observed anchor")
    if not len(near):
        times = down[(down-origin/rate)*direction > tol][::direction]
        if not allow_nearby or not len(times):
            raise ValueError("No unique observed anchor")
        shift = int(round(times[0]*rate))-origin
        if abs(shift) > 3*m*step:
            raise ValueError("No nearby inward downbeat")
    size = n if n >= 3*m else 4*m
    model = q+shift
    if size != n:
        # Only supply a ruler for interpreting locally observed intervals.
        # propose_bar_clock insists on data through the additional bars.
        model = np.rint(origin+shift+direction*step*np.arange(size+1)).astype(np.int64)
        model = model[::direction]
    if model[0] < 0:
        raise ValueError("Insufficient preceding bars")
    out = propose_bar_clock(marks, down, model, rate, role=role, beats_per_bar=m)
    clock = np.asarray(out["quarter_frames"], dtype=np.int64)[::direction][:n+1].copy()
    before = q[::direction]
    if size != n:
        if not np.any(np.abs(down-clock[-1]/rate) <= .5/rate):
            valid, _, which = _support(clock[-1:]/rate, marks, tol)
            if not valid[0]:
                raise ValueError("No terminal observation in the requested interval")
            clock[-1] = round(marks[which[0]]*rate)
        if np.min(np.diff(subdivision_guides(clock[::direction]))) < .06*rate:
            raise ValueError("Unusable trimmed subdivision")
    # Score comparable positions in the requested excerpt. Do not give
    # its short interior the support measured in additional bars.
    body = clock[1:-1]/rate
    i = np.searchsorted(down, body-.5/rate)
    interior = i == np.searchsorted(down, body+.5/rate, side="right")
    ok, _, _ = _support(body, marks, tol)
    prior, _, _ = _support(before[1:-1]/rate, marks, tol)
    voters = int(interior.sum())
    current = int((ok & interior).sum())
    if not voters or current < .80*voters:
        raise ValueError("No independent beat support in requested interval")
    return dict(
        quarter_frames=clock[::direction].tolist(), role=role, beats_per_bar=m,
        anchor_frame=int(clock[0]), anchor_delta_frames=shift,
        terminal_delta_frames=int(clock[-1]-before[-1]),
        maximum_guide_move_frames=int(np.max(np.abs(clock-before))),
        interior_count=voters, supported_interiors=current,
        previous_supported_interiors=int((prior & interior).sum()),
        context_quarters=size, context_by_third=out["by_third"],
        context_strides=out["strides"], context_interior_median_seconds=out["interior_median_seconds"],
        purpose="different source window, measure separately" if shift else out["purpose"],
    )
