"""Follow every observed subdivision through a deck and its stereo master.

The source clock can be fractional after mapping. Round only to select
samples, keep the exact residual for comparisons. A second reading from
the deck itself helps localise a disagreement. It cannot replace missing
evidence in the direct source-to-master measurement.
"""
from __future__ import annotations

from fractions import Fraction
from numbers import Integral

from . import attack_readback as rb
from .attack_displacement import exact_projection
from .derived_audio import derived_scope
from .onset_sum import recheck_sum


def _integer(value):
    if not isinstance(value, Integral) or isinstance(value, bool):
        raise ValueError("Expected integer PCM frames")
    return int(value)


def clock(cells, source, output):
    """Map old ticks and the selected offsets onto the measured deck clocks."""
    x = list(map(_integer, source))
    y = list(map(_integer, output))
    if (len(cells) % 4 or len(cells)+1 != len(x) or len(x) != len(y) or not cells
            or y[0] != 0 or any(a >= b for a, b in zip(y, y[1:]))):
        raise ValueError("Expected a complete deck and its closing edge")
    records, positions = [], []
    for i, cell in enumerate(cells):
        tick, role, offset, change = cell
        tick = _integer(tick)
        if tick+_integer(change) != x[i]:
            raise ValueError("Different source anchors")
        if role not in {"drums", "other", "bass", "unconfirmed"} or (
                (offset is None) != (role == "unconfirmed")):
            raise ValueError("Missing or fabricated source observation")
        frame = None if offset is None else tick+_integer(offset)
        status = "unconfirmed" if frame is None else (
            "measured" if x[0] <= frame < x[-1] else "outside_clip")
        positions.append((i, frame, status, frame is not None, None))
        records.append(dict(slot=i, role=role, source=frame, status=status))
    relative = exact_projection(positions, y[:-1], (x, y))
    for row, target, phase in zip(records, y[:-1], relative, strict=True):
        exact = None if phase is None else target+Fraction(*phase)
        sample = None if exact is None else round(exact)
        if sample is not None and not y[0] <= sample < y[-1]:
            row["status"] = "outside_output"
        row.update(phase=phase, grid=target, target=sample)
    return records


def _probe(views, signal, centre, n, rate, *, extended=False):
    if not 0 <= centre < len(signal):
        return "edge", None, {}
    clip = rb._extract(signal, centre, n)
    if clip is None or views is None:
        return "edge", None, {}
    direct = rb._delay(views[0], rb._views(clip, rate), n, rate, extended=extended)
    proof = dict(direct=direct)
    combined = direct
    status = "direct" if rb._support(direct) else "insufficient"
    if extended or status == "insufficient":
        filtered = rb._delay(views[1], rb._filtered(clip, rate), n, rate, extended=extended)
        proof["bands"] = filtered
        combined = direct+filtered
        if status == "insufficient" and sum(map(rb._full_band, filtered)) >= 2:
            status = "independent_bands"
    span = rb._span(combined)
    if span is not None and (span[1]-span[0])*4000 > rate:
        return "conflict", None, proof
    return status, None if status == "insufficient" else span, proof


def isolated(source, deck, frame, target, rate, *, extended=False):
    """Read the isolated deck without fitting a fictitious opposing signal."""
    rate = _integer(rate)
    if not 32000 <= rate <= 192000:
        raise ValueError("Independent spectral probes require at least 32 kHz")
    target = _integer(target)
    if not 0 <= target < len(deck):
        raise ValueError("Invalid target time")
    n = round(rate*.097)
    x = rb._extract(source, frame, n)
    views = None if x is None else (rb._views(x, rate), rb._filtered(x, rate))
    observations, bounds = [], []
    for seconds in (0., -.010375, .010375, -.0005, .0005):
        d = round(rate*seconds)
        status, span, proof = _probe(views, deck, target+d, n, rate, extended=extended)
        signed = None if span is None else [lag+d for lag in span]
        if signed is not None:
            bounds.extend(signed)
        observations.append(dict(delta=d, signed=signed, probe=dict(status=status, **proof)))
    stable = len(bounds) == 10 and (max(bounds)-min(bounds))*4000 <= rate
    return dict(observations=observations, stable_range=[min(bounds), max(bounds)] if stable else None)


@derived_scope(limit_bytes=16 * 1024**2)
def follow(source, deck, other, master, row, rate):
    """Collect all three observations, including failures and opponent nulls."""
    if len(deck) != len(other) or len(deck) != len(master):
        raise ValueError("Unaligned output tracks")
    if row["status"] != "measured":
        raise ValueError("Pass a measured source time in range")
    frame, centre = row["source"], row["target"]
    # Measuring the deck against the master at the intended location is
    # independent of either source comparison. No clock adjustment is allowed.
    return dict(isolated=isolated(source, deck, frame, centre, rate),
                master=recheck_sum(source, master, other, frame, centre, rate),
                transfer=recheck_sum(deck, master, other, centre, centre, rate))


def residual(row, span):
    """Return signed rational errors relative to the intended mapped attack."""
    if span is None:
        return
    lo, hi = map(_integer, span)
    if lo > hi or row["status"] != "measured":
        raise ValueError("Inconsistent measurement")
    correction = _integer(row["target"])-_integer(row["grid"])-Fraction(*row["phase"])
    return lo+correction, hi+correction


def classify(row, intervals, rate):
    """Only agreement across the three direct measurements can corroborate timing."""
    rate = _integer(rate)
    if row["status"] != "measured":
        return row["status"]
    body, final = (residual(row, intervals[k]) for k in ("isolated", "master"))
    after = intervals["transfer"]
    if body is None:
        return "no_isolated_match"
    if final is None:
        return "no_master_match"
    if after is None:
        return "no_transfer_match"
    # The third probe starts in the output domain. It has no fractional correction.
    if max(map(abs, after))*4000 > rate:
        return "transfer_disagreement"
    if (max(body+final)-min(body+final))*4000 > rate:
        return "source_disagreement"
    error = max(map(abs, body+final))
    if error*4000 <= rate:
        return "within_250us"
    return "within_3ms" if error*1000 <= 3*rate else "over_3ms"
