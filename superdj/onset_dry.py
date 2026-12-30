"""Read the actual warped audio before combining the decks."""
from __future__ import annotations

from collections import Counter
from fractions import Fraction

import numpy as np

from . import onset_review as checks
from . import onset_route as route


def read_contact(source, deck, frame, target, rate):
    """The same five signed observations on an array or a complete local crop."""
    data = route.isolated(source, deck, frame, target, rate)
    obs = [[v["delta"], v["probe"]["status"], v["signed"]] for v in data["observations"]]
    record = [obs, []]
    if checks.interval("isolated", record, rate) != data["stable_range"]:
        raise ValueError("Inconsistent isolated range")
    return record


def measure(source, deck, rows, rate):
    """Measure five displaced witnesses at each source click. No master input."""
    rate = route._integer(rate)
    if not 32000 <= rate <= 192000 or not rows or len(rows) % 4:
        raise ValueError("Invalid preflight rate or subdivisions")
    for signal in (source, deck):
        if (not isinstance(signal, np.ndarray) or signal.ndim != 2 or signal.shape[1] != 2
                or signal.dtype != np.float32 or not np.isfinite(signal).all()):
            raise ValueError("Expected finite float32 stereo samples")
    if np.shares_memory(source, deck):
        raise ValueError("Use separate source and rendered samples")
    records = []
    for i, row in enumerate(rows):
        if row["slot"] != i or not 0 <= row["grid"] < len(deck):
            raise ValueError("Mismatched timing grid")
        if row["status"] != "measured":
            records.append(None)
            continue
        if not 0 <= row["source"] < len(source):
            raise ValueError("Incomplete source samples")
        records.append(read_contact(source, deck, row["source"], row["target"], rate))
    return records


def _disposition(error, rate, legs):
    """Allow for a later 250 us source/master agreement interval per deck."""
    if error is None:
        return "unknown"
    worst = max(map(abs, error))
    if worst*1000 > 3*rate:
        return "over_3ms"
    if worst*4000 > (12-legs)*rate:
        return "near_3ms"
    return "within_250us" if worst*4000 <= rate else "within_3ms"


def _stamp(slot, grid, actual, intended, rate, legs):
    err = None if actual is None else tuple(x-intended for x in actual)
    return dict(slot=slot, grid=grid, vs_grid=checks._grade(actual, rate),
                grid_samples=None if actual is None else list(map(int, actual)),
                intended_phase=[intended.numerator, intended.denominator],
                error_samples=None if err is None else checks._encode(*err),
                verdict=_disposition(err, rate, legs))


def positions(rows, records, pins, rate):
    """Reconstruct signed output phases using pre-existing grid pins only."""
    pins = list(map(route._integer, pins))
    rate = route._integer(rate)
    if (not rows or len(rows) % 4 or not 32000 <= rate <= 192000 or pins != sorted(set(pins))
            or not set(pins) <= set(range(len(rows)))):
        raise ValueError("Invalid locked positions, clock or rate")
    fixed = set(pins)
    out = []
    for i, (row, record) in enumerate(zip(rows, records, strict=True)):
        if row["slot"] != i:
            raise ValueError("Changed subdivision order")
        target = checks.shifted_target(row, i in fixed)
        if row["status"] != "measured":
            if record is not None:
                raise ValueError("No verified source event for this measurement")
            out.append(dict(row, verdict=row["status"], grid_samples=None))
            continue
        if record is None:
            raise ValueError("Missing deck measurement")
        span = checks.interval("isolated", record, rate)
        actual = route.residual(dict(row, phase=[0, 1]), span)
        stamp = _stamp(i, row["grid"], actual, Fraction(*target["phase"]), rate, 1)
        out.append(dict(row, locked=i in fixed, **stamp))
    return out


def _pairs(a, b, rate):
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        if x["slot"] != i or y["slot"] != i or x["grid"] != y["grid"]:
            raise ValueError("Deck clocks do not coincide")
        if x["role"] != "drums" or y["role"] != "drums":
            continue
        if x["status"] != "measured" or y["status"] != "measured":
            yield dict(slot=i, grid=x["grid"], verdict="unknown")
            continue
        left, right = x["grid_samples"], y["grid_samples"]
        actual = None if left is None or right is None else (right[0]-left[1], right[1]-left[0])
        intended = Fraction(*y["intended_phase"])-Fraction(*x["intended_phase"])
        yield _stamp(i, x["grid"], actual, intended, rate, 2)


def assess(left, right, rate):
    """Absolute timing and B minus A. An uncertain match is never clearance."""
    rate = route._integer(rate)
    a, b = [positions(*side, rate) for side in (left, right)]
    rows = dict(a=a, b=b, b_minus_a=list(_pairs(a, b, rate)))
    summary = {k: dict(Counter(w["verdict"] for w in side)) for k, side in rows.items()}
    todo = {k: [] for k in ("over_3ms", "near_3ms", "unknown", "within_3ms")}
    for key, series in rows.items():
        for w in series:
            if w["verdict"] in todo:
                todo[w["verdict"]].append([key, w["slot"]])
    return dict(schema="dry-pair-readback-v1", cleared=False, advisory_only=True,
                master_checked=False, playback_changed=False, rate=rate,
                summary=summary, review=todo, rows=rows)
