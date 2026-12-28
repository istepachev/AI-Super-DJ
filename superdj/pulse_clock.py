"""Construct local search guides from a supplied 3/4 or 4/4 bar clock.

The guides can be interleaved with missing attacks. Never return detections
from this function or use interpolated positions as corroborating evidence.
"""
from numbers import Integral

import numpy as np


def _positions(seq):
    v = np.asarray(seq)
    if (v.ndim != 1 or v.dtype.kind not in 'iuf' or not len(v)
            or not np.isfinite(v).all() or v[0] < 0 or not np.all(v[1:] > v[:-1])):
        raise ValueError('Expected finite, increasing nonnegative time stamps')
    return v.astype(float)


def subdivision_guides(quarter_frames, *, origin_frame=0, subdivision_frames=None):
    """Return all four divisions and exclude the terminal boundary.

    An optional recorded clock supplies every interior position, in the
    same coordinates as the quarters. Keep it sample-exact, require each
    entry to belong to its own subdivision and never count it as an attack.

    Arithmetic is relative to the beginning of each beat. Avoid cumulative
    rounding, including for long sources and changing tempo. Half-sample
    ties refer to the full recording, even on an odd-start crop.
    """
    if (not isinstance(origin_frame, Integral) or isinstance(origin_frame, bool)
            or origin_frame < 0):
        raise ValueError('Invalid source clock origin')
    frames = np.asarray(quarter_frames)
    if (frames.ndim != 1 or len(frames) < 2 or frames.dtype.kind not in 'iu'
            or frames[0] < 0 or frames.max() > np.iinfo(np.int64).max // 4
            or not np.all(frames[1:] > frames[:-1])):
        raise ValueError('Invalid source frame clock')
    frames = frames.astype(np.int64)
    widths = np.diff(frames)
    if np.any(widths < 4):
        raise ValueError('Not enough frames to subdivide')
    # Round ties to even, using integers throughout.
    whole, fraction = np.divmod(frames[:-1,None]*4 + widths[:,None]*np.arange(4), 4)
    odd = whole % 2 != int(origin_frame) % 2
    regular = (whole + ((fraction > 2) | ((fraction == 2) & odd))).ravel()
    if subdivision_frames is None:
        return regular
    values = np.asarray(subdivision_frames, dtype=object)
    if (values.shape != regular.shape or any(
            not isinstance(t, Integral) or isinstance(t, bool) or not 0 <= t < int(frames[-1])
            for t in values)):
        raise ValueError("Expected one integer per source subdivision, excluding the terminal boundary")
    recorded = values.astype(np.int64)
    if not np.array_equal(recorded[::4], frames[:-1]) or np.any(np.diff(recorded) <= 0):
        raise ValueError("Recorded positions must increase and preserve all quarter frames")
    # Use integer midpoints between adjacent labels. A position on the
    # midpoint is ambiguous and must not be assigned to either side.
    steps = np.diff(np.r_[regular, frames[-1]])
    shifts = 2*(recorded-regular)
    if np.any(shifts >= steps) or np.any(-shifts[1:] >= steps[:-1]):
        raise ValueError("Recorded position crosses a subdivision boundary")
    return recorded


def local_guides(beats, downbeats, rate, boundary_seconds, role, *, beats_per_bar, bars=4):
    """Find an adjacent complete metrical window for a damaged input grid.

    Bar spacing comes from local downbeat observations, not the global BPM.
    Doubled and missing quarter labels never change the number of divisions.
    Ambiguous bar timing is reported instead of guessing a meter. Only for
    analysis. This function does not change a user's locked cue or source.
    """
    if (not isinstance(beats_per_bar, Integral) or beats_per_bar not in (3, 4)
            or not isinstance(bars, Integral) or isinstance(bars, bool) or not 1 <= bars <= 64
            or not isinstance(rate, Integral) or not 16000 <= rate <= 192000
            or role not in ('head', 'tail') or not np.isfinite(boundary_seconds)
            or boundary_seconds < 0):
        raise ValueError('Invalid meter, extent, boundary or track role')
    quarters, starts = _positions(beats), _positions(downbeats)
    if len(starts) < 4:
        raise ValueError('Insufficient local bar evidence')
    gap = np.diff(starts)
    nearest = np.argsort(np.abs(starts[:-1]-boundary_seconds), kind='stable')[:12]
    nominal = float(np.median(gap[nearest]))
    if not .24 <= nominal/beats_per_bar <= 1.5:
        raise ValueError('Bar period outside the measurement range')
    fits = np.abs(gap[nearest]-nominal) <= nominal*.12
    if np.count_nonzero(fits) < max(3, np.ceil(.55*len(nearest))):
        raise ValueError('Ambiguous bar spacing')
    nominal = float(np.median(gap[nearest[fits]]))
    # Stay on the requested side of the boundary. Select a neighbouring
    # complete window only when there are measured bar endpoints.
    end_positions = np.flatnonzero(starts <= boundary_seconds+.5/rate)[::-1]
    begin_positions = np.flatnonzero(starts >= boundary_seconds-.5/rate)
    for index in (end_positions if role == 'tail' else begin_positions):
        anchor = starts[index]
        if abs(anchor-boundary_seconds) > 3*nominal:
            break
        targets = anchor + np.arange(-bars if role == 'tail' else 0,
                                     1 if role == 'tail' else bars+1)*nominal
        matched = []
        for t in targets:
            near = starts[abs(starts-t) <= nominal*.12]
            matched.append(float(near[0]) if len(near) == 1 else None)
        seen = [i for i, t in enumerate(matched) if t is not None]
        if (0 not in seen or bars not in seen or len(seen) < .7*(bars+1)
                or max(np.diff(seen)) > 2):
            continue
        bar_times = np.interp(np.arange(bars+1), seen, [matched[i] for i in seen])
        predicted = np.interp(np.arange(bars*beats_per_bar+1)/beats_per_bar,
                              np.arange(bars+1), bar_times)
        grid = predicted.copy()
        inferred = []
        for i, stamp in enumerate(predicted):
            if i % beats_per_bar == 0:
                if i//beats_per_bar not in seen:
                    inferred.append(i)
                continue
            close = quarters[abs(quarters-stamp) <= min(.045, .12*nominal/beats_per_bar)]
            if len(close) == 1:
                grid[i] = close[0]
            else:
                inferred.append(i)
        frames = np.rint(grid*rate).astype(np.int64)
        ticks = subdivision_guides(frames)
        if np.min(np.diff(ticks)) < .06*rate:
            continue
        return dict(quarter_frames=frames.tolist(), guide_frames=ticks.tolist(),
                    inferred_indices=inferred, beats_per_bar=int(beats_per_bar),
                    boundary_distance_seconds=float(abs(anchor-boundary_seconds)),
                    purpose='search only; no attack inferred')
    raise ValueError('No bounded neighbouring bar window')
