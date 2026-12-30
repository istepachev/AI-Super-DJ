"""An extra, bidirectional check for short events in a stretched deck.

A trailing texture match alone is insufficient to identify an attack.
This diagnostic does not change the standard direct or spectral evidence.
"""
from __future__ import annotations

import numpy as np

from . import attack_readback as rb, onset_horizon as horizon, onset_review as checks
from .onset_bass_profile import _filter
from .onset_route import _integer
from .onset_sweep_model import _innovation
from .source_deck_fronts import _match


_MODELS = ((4, .040, .006), (10, .060, .003), (20, .075, .009))
_SPANS = ((.00025, .001), (.0006, .002), (.0007, .003), (.0007, .005),
          (.0007, .009), (.001, .016), (.001, .024))


def _views(x, y, a, b, rate):
    radius = round(rate*.065)
    windows = [v[p-radius-1:p+radius] for v, p in ((x, a), (y, b))]
    dx, dy = [np.diff(z, axis=0) for z in windows]
    for order, pre, distance in _MODELS:
        gap, length = round(rate*distance), round(rate*pre)
        # Learn both channel predictors from the reference *before* this
        # hit. On the way back the other recording is the reference.
        _, kernel = _innovation(x[a-gap-length-order:a-gap], length, order)
        u, v = [_filter(z[p-radius-order:p+radius], kernel)[order:]
                for z, p in ((x, a), (y, b))]
        yield u, v, radius
    yield dx, dy, radius
    yield np.diff(dx, n=2, axis=0), np.diff(dy, n=2, axis=0), radius-1
    for axis in (np.array((1., 1.)), np.array((1., -1.))):
        yield (dx@axis)[:, None], (dy@axis)[:, None], radius


def _read(views, shift, rate):
    reach, separation = round(rate*.025), round(rate*.00045)
    support = []
    heard = []
    for left, right, t in views:
        mask = 0
        for k, (before, after) in enumerate(_SPANS):
            start, end = t-round(before*rate), t+round(after*rate)
            wave = left[start:end]
            block = right[start+shift-reach:end+shift+reach]
            if len(block) != len(wave)+2*reach:
                raise ValueError("Incomplete measurement interval")
            index, score, rival = _match(block, wave, separation)
            gap = score-rival
            if (abs(index-reach) >= reach or score < .65 or gap < .08
                    or not np.isfinite(score+gap)):
                continue
            reference = float(np.mean(wave**2))
            observed = float(np.mean(block[index:index+len(wave)]**2))
            if min(reference, observed) < 1.e-10:
                continue
            heard.append(int(shift+index-reach))
            if score >= .70 and gap >= .12 and .005 < reference/observed < 200:
                mask |= 1 << k
        support.append(mask)
    return dict(masks=support, votes=heard)


def _supported(row):
    masks = list(map(_integer, row["masks"]))
    if len(masks) != 7 or any(not 0 <= w < 128 for w in masks):
        raise ValueError("Invalid scale support")
    if not sum(m.bit_count() for m in masks) <= len(row["votes"]) <= 49:
        raise ValueError("Incomplete strong readings")
    models = masks[:3]
    return (all(m.bit_count() >= 2 for m in models)
            and sum(bool(m & 7) for m in models) >= 2 and any(masks[3:]))


def _limits(votes, rate):
    return bool(votes and (max(votes)-min(votes))*4000 <= rate)


def _ready(response, rate):
    # A contact outside the common search area cannot receive independent
    # confirmation at the other four origins. Do not extrapolate a margin.
    return (_supported(response) and _limits(response["votes"], rate)
            and max(map(abs, response["votes"])) <= round(rate*.015))


def _independent(x, y, a, b, rate):
    """No strong direct or spectral contender may be ignored."""
    span = round(.097*rate)
    found = []
    reference = x[a-span:a+span]
    ref = rb._views(reference, rate)+tuple(rb._filtered(reference, rate))
    for delta in _centres(rate):
        part = y[b+delta-span:b+delta+span]
        compare = rb._views(part, rate)+tuple(rb._filtered(part, rate))
        for band in rb._delay(ref, compare, span, rate, extended=True):
            found.extend(v+delta for v in rb._votes(band))
    return sorted(set(found))


def _centres(rate):
    step, wide = round(.0005*rate), round(.010375*rate)
    return 0, -step, step, -wide, wide


def _both(x, y, a, b, rate):
    forward = list(_views(x, y, a, b, rate))
    central = _read(forward, 0, rate)
    if not _ready(central, rate):
        return dict(status="insufficient", central=central)
    votes = sorted(central["votes"])
    candidate = votes[(len(votes)-1)//2]
    # The reverse template is cut at the forward contact but is free to
    # select any match over the full search radius.
    backward = list(_views(y, x, b+candidate, a, rate))
    readings = []
    for shift in _centres(rate):
        direct = central if not shift else _read(forward, shift, rate)
        back = _read(backward, shift, rate)
        readings.append([shift, direct, back])
    independent = _independent(x, y, a, b, rate)
    return dict(status="observed", candidate=candidate, readings=readings,
                independent=independent)


def _combine(record, rate):
    if record["status"] == "insufficient":
        central = record["central"]
        if _ready(central, rate):
            raise ValueError("Missing second search")
        return
    if record["status"] != "observed":
        raise ValueError("Unknown observation type")
    c = _integer(record["candidate"])
    rows = record["readings"]
    if [_integer(v[0]) for v in rows] != list(_centres(rate)):
        raise ValueError("Changed probe spacing")
    direct = sorted(map(_integer, rows[0][1]["votes"]))
    if not _ready(rows[0][1], rate) or direct[(len(direct)-1)//2] != c:
        raise ValueError("Inconsistent chosen contact")
    all_times = list(map(_integer, record["independent"]))
    for dx, one, two in rows:
        for response, reverse in ((one, False), (two, True)):
            times = list(map(_integer, response["votes"]))
            if any(abs(t-dx) >= round(.025*rate) for t in times):
                raise ValueError("Inconsistent signed observations")
            if not _supported(response):
                return
            all_times.extend(c-v if reverse else v for v in times)
    if _limits(all_times, rate):
        return [min(all_times), max(all_times)]


def _motions(rate):
    step, wide = round(rate*.0005), round(rate*.004)
    return 0, -step, step, -wide, wide


def _sample_rate(rate):
    if not 32000 <= _integer(rate) <= 192000:
        raise ValueError("Unsupported sample rate")


def measure(source, deck, frame, target, rate):
    """Observe the native and warped attacks without access to the mix."""
    _sample_rate(rate)
    size = round(rate*.112)
    x, y = rb._extract(source, frame, size), rb._extract(deck, target, size)
    if x is None or y is None:
        return dict(rate=rate, status="boundary")
    trials = []
    for motion in _motions(rate):
        # Move the observation in the input, without interpolation or
        # wrapping. The full search on the way back starts from scratch.
        seen = _both(x, y, size, size-motion, rate)
        trials.append([motion, seen])
        if _combine(seen, rate) is None:
            return dict(rate=rate, status="unconfirmed", trials=trials)
    far = round(.046*rate)
    controls = {}
    for key, observed, offset in (("reverse", y[::-1], 0), ("negative", -y, 0),
                                  ("early", y, -far), ("late", y, far),
                                  ("silence", np.zeros_like(y), 0)):
        controls[key] = _read(_views(x, observed, size, size+offset, rate), 0, rate)
    return dict(rate=rate, status="complete", trials=trials, controls=controls)


def conclude(report):
    """Return a signed interval only if all origins and controls agree."""
    rate = report["rate"]
    _sample_rate(rate)
    if report["status"] == "boundary":
        return dict(status="boundary")
    tests = report["trials"]
    shifts = tuple(_integer(k) for k, _ in tests)
    expected = _motions(rate)
    if not shifts or shifts != expected[:len(shifts)]:
        raise ValueError("Wrong movement controls")
    matched = []
    for i, (delta, row) in enumerate(tests):
        span = _combine(row, rate)
        if span is None:
            if i != len(tests)-1 or report["status"] != "unconfirmed":
                raise ValueError("Invalid stop point")
            return dict(status="unconfirmed", failed_at=delta)
        matched.extend(t-delta for t in span)
    if shifts != expected or report["status"] != "complete":
        raise ValueError("Incomplete movement controls")
    nulls = report["controls"]
    if set(nulls) != {"reverse", "negative", "early", "late", "silence"}:
        raise ValueError("Incomplete negative controls")
    alarms = sorted(k for k, row in nulls.items() if _supported(row))
    if alarms:
        return dict(status="ambiguous", alarms=alarms)
    if not _limits(matched, rate):
        return dict(status="inconsistent")
    return dict(status="corroborated", samples=[min(matched), max(matched)])


def compare(previous, report, rate):
    """Distinguish a new candidate from an old reading and a narrower search.

    Keep any contradiction in the original five probes, even if a different
    search finds just one plausible answer. This is not a master reading.
    """
    if report["rate"] != rate:
        raise ValueError("Changed sample clock")
    before = checks.interval("isolated", previous, rate)
    result = conclude(report)
    status = result["status"]
    if status != "corroborated":
        return result
    times = list(result["samples"])
    for _, kind, observed in previous[0]:
        if kind in {"conflict", "edge"}:
            return dict(status="prior_"+kind)
        if observed is not None:
            times.extend(observed)
    if not _limits(times, rate):
        return dict(status="competing")
    if before is not None:
        status = "repeated"
    elif horizon.boundary("isolated", previous, rate):
        status = "search_boundary"
    else:
        status = "additional"
    return dict(status=status, samples=[min(times), max(times)])
