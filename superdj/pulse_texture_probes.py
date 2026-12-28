"""Measure held-out waveform landmarks under reversible interventions."""

import numpy as np

from .pulse_bass_tap import _assigned
from .pulse_texture_direction import find_repeats


def _trials(rate):
    # The long motions check the shape. The single-sample motions catch
    # annotations tied to the guide instead of the sound.
    moves = {0, 1, -1}
    for v in (12, 24, 25, 141, 309, 816, 1289):
        n = round(rate*v/48000)
        moves.update((-n, n))
    for delta in sorted(moves):
        yield "move", delta
    for mode in ("silence", "reverse"):
        yield mode, 0
    for ms in (.25, .5, 4, 12):
        yield "mute", round(rate*ms/1000)
    for ms in (4, 12):
        yield "mirror", round(rate*ms/1000)
        yield "replace", round(rate*ms/1000)
    for delta in (3853, 11537):
        for direction in (-1, 1):
            yield "exchange", direction*round(rate*delta/48000)
    for delta in (24, 48, 123, 144, 179):
        for direction in (-1, 1):
            yield "move_core", direction*round(rate*delta/48000)


def _sample(source, frame, offsets, mode, delta, rate):
    if mode == "move":
        return source[frame+offsets-delta]
    y = source[frame+offsets]
    if mode == "silence":
        y.fill(0.)
        return y
    if mode == "reverse":
        return y[::-1]
    if mode in ("exchange", "move_core"):
        width = round(rate*(.012 if mode == "exchange" else .004))
    else:
        width = delta
    inside = abs(offsets) < width
    if mode == "mute":
        y[inside] = 0.
    elif mode == "mirror":
        y[inside] = source[frame-offsets[inside]]
    else:
        donor = {"exchange": delta, "move_core": -delta, "replace": round(.1625*rate)}[mode]
        y[inside] = source[frame+offsets[inside]+donor]
    return y


def verify_texture(source, ticks, rate, models, rows, origin):
    """Re-detect the same model from scratch in each unrolled excerpt.

    The test crop is fixed at the original *observed* location, not at
    the displaced one. The new search is free to move in either direction.
    The original assignment to a grid slot must still be checked separately.
    """
    half = round(.100*rate)
    offsets = np.arange(-half-1, half)
    tests = list(_trials(rate))
    batch_size = max(1, round(32*48000/rate))
    # Moved centres and donors may never wrap or require zero padding.
    margin = max(half+1+max(abs(v) for tag, v in tests if tag == "move"),
                 round(11537*rate/48000)+round(.012*rate))
    by_model = {}
    for j, row in enumerate(rows):
        frame = row["frame"]-origin
        if not (margin <= frame < len(source)-margin):
            row["validation"] = dict(status="edge", tested=0)
            continue
        by_model.setdefault(row["model"], []).append(j)
    for model, indices in by_model.items():
        reports = {j: [] for j in indices}
        tasks = [(j, tag, delta) for j in indices for tag, delta in tests]
        for k in range(0, len(tasks), batch_size):
            block = tasks[k:k+batch_size]
            data = np.stack([_sample(source, rows[j]["frame"]-origin, offsets, tag, delta, rate)
                             for j, tag, delta in block])
            centres = np.arange(len(block), dtype=np.int64)*len(offsets)+half+1
            found = find_repeats(data.reshape(-1, 2), centres, rate, [models[model]])
            for local, (j, tag, delta) in enumerate(block):
                candidates = found.get(local, [])
                expected = delta if tag == "move" else None
                hit = candidates[0] if len(candidates) == 1 else {}
                actual = hit.get("offset")
                ok = expected == actual and len(candidates) <= 1
                reports[j].append(dict(trial=tag, samples=delta, expected=expected,
                                       actual=actual, bounds=hit.get("bounds"), exact=ok))
        for j in indices:
            trials = reports[j]
            row = rows[j]
            bounds = list(row["corroborating_frames"])
            for p in trials:
                if p["exact"] and p["expected"] is not None:
                    bounds.extend(row["frame"]+u-p["expected"] for u in p["bounds"])
            lo, hi = min(bounds), max(bounds)
            status = "verified"
            if not all(p["exact"] for p in trials):
                status = "unstable"
            elif (hi-lo)*4000 > rate:
                status = "span"
            else:
                k = row["slot"]
                if not _assigned(ticks, k, [lo-row["guide"], hi-row["guide"]]):
                    status = "ambiguous_slot"
            if status == "verified":
                row["corroborating_frames"] = [lo, hi]
            row["validation"] = dict(status=status, tested=len(trials),
                                     passed=sum(p["exact"] for p in trials),
                                     bounds=[lo, hi], probes=trials)
