"""Compact signed observations along a transition. Preserve every non-detection."""
from __future__ import annotations

from collections import Counter
from fractions import Fraction

from . import onset_route as route


PATHS = ("isolated", "master", "transfer")
_GOOD = {"direct", "masked", "masked_bands", "independent_bands", "equalized",
         "equalized_bands"}
_UNKNOWN = {"edge", "insufficient", "indistinguishable", "conflict"}


def compact(proof, rate):
    """Retain the complete shift and null results. Recompute the aggregate."""
    if set(proof) != set(PATHS):
        raise ValueError("Incomplete route")
    record = []
    for key in PATHS:
        item = proof[key]
        checks = [[v["delta"], v["probe"]["status"], v["signed"]] for v in item["observations"]]
        record.append([checks, item.get("negatives", [])])
    if intervals(record, rate) != {key: proof[key]["stable_range"] for key in PATHS}:
        raise ValueError("Inconsistent aggregate")
    return record


def _span(status, bounds, rate):
    if status in _UNKNOWN and bounds is None:
        return
    if status not in _GOOD or not isinstance(bounds, list) or len(bounds) != 2:
        raise ValueError("Inconsistent readback status")
    a, b = map(route._integer, bounds)
    if a > b or (b-a)*4000 > rate or max(abs(a), abs(b)) > rate*.028:
        raise ValueError("Invalid signed interval")
    return a, b


def _check_path(key, status):
    if (key == "isolated" and status not in {"edge", "insufficient", "conflict", "direct",
                                             "independent_bands"} or
            key != "isolated" and status == "independent_bands"):
        raise ValueError("Method does not apply to this signal pair")


def interval(key, record, rate):
    """Validate a single link, even when no master has been rendered yet."""
    rate = route._integer(rate)
    if key not in PATHS or not 32000 <= rate <= 192000:
        raise ValueError("Invalid signal route or rate")
    deltas = [round(rate*d) for d in (0., -.010375, .010375, -.0005, .0005)]
    checks, nulls = record
    if len(nulls) not in ((0,) if key == "isolated" else (0, 4)):
        raise ValueError("Incomplete absence checks")
    bounds = []
    for expected, (d, status, value) in zip(deltas, checks, strict=True):
        if route._integer(d) != expected:
            raise ValueError("Changed displacement")
        _check_path(key, status)
        result = _span(status, value, rate)
        if result is not None:
            bounds.extend(result)
    if key != "isolated" and not nulls and checks[0][1] != "edge":
        raise ValueError("Missing opponent")
    absent = []
    for status, value in nulls:
        _check_path(key, status)
        absent.append(_span(status, value, rate))
    stable = (len(bounds) == 10 and (max(bounds)-min(bounds))*4000 <= rate
              and all(result is None for result in absent))
    return [min(bounds), max(bounds)] if stable else None


def intervals(record, rate):
    """A missing shift or a single false positive withholds the entire estimate."""
    return {key: interval(key, link, rate) for key, link in zip(PATHS, record, strict=True)}


def shifted_target(row, pin):
    """Pins are pre-existing, not chosen for a smaller readback error.

    The raw measurement stays centred at the original search location.
    Only the declared intent, relative to grid, is different after a pin.
    """
    if not pin:
        return row
    if row["role"] != "drums" or row["status"] != "measured":
        raise ValueError("Grid lock without a measured drum")
    return dict(row, phase=[0, 1])


def _encode(a, b):
    return [[x.numerator, x.denominator] for x in (a, b)]


def _grade(value, rate):
    if value is None:
        return "absent"
    maximum = max(map(abs, value))
    if maximum*4000 <= rate:
        return "within_250us"
    return "within_3ms" if maximum*1000 <= 3*rate else "over_3ms"


def describe(row, record, rate, pin=False):
    """Separate nominal stretch, planned correction and observed grid phase."""
    goal = shifted_target(row, pin)
    if row["status"] != "measured":
        if record is not None:
            raise ValueError("Unobserved position with fabricated proof")
        return dict(row, verdict=row["status"], intended_phase=goal["phase"])
    spans = intervals(record, rate)
    result = dict(row, signed=spans, intended_phase=goal["phase"], locked=pin,
                  vs_stretch=route.classify(row, spans, rate),
                  verdict=route.classify(goal, spans, rate))
    for k in ("isolated", "master"):
        phase = route.residual(dict(row, phase=[0, 1]), spans[k])
        shift = route.residual(goal, spans[k])
        result[k] = dict(vs_grid=_grade(phase, rate), vs_intent=_grade(shift, rate),
                         grid_samples=None if phase is None else list(map(int, phase)),
                         error_samples=_encode(*shift) if shift is not None else None)
    return result


def compare(tail, head, rate):
    """Compare B minus A, including every possible endpoint of each interval."""
    results = []
    for i, (a, b) in enumerate(zip(tail, head, strict=True)):
        if a["slot"] != i or b["slot"] != i or a["grid"] != b["grid"]:
            raise ValueError("Mismatched paired output clock")
        if not (a["role"] == b["role"] == "drums"):
            continue
        valid = {"within_250us", "within_3ms", "over_3ms"}
        if a["verdict"] not in valid or b["verdict"] not in valid:
            results.append(dict(slot=i, verdict="unknown"))
            continue
        ax, bx = [row["master"]["grid_samples"] for row in (a, b)]
        phase = (bx[0]-ax[1], bx[1]-ax[0])
        intended = Fraction(*b["intended_phase"])-Fraction(*a["intended_phase"])
        errors = tuple(k-intended for k in phase)
        results.append(dict(slot=i, vs_grid=_grade(phase, rate), verdict=_grade(errors, rate),
                            grid_samples=list(phase), error_samples=_encode(*errors)))
    return results


def statistics(rows):
    return dict(Counter(r["verdict"] for r in rows))
