"""Identify a stereo excerpt on a mixed timeline using local curvature.

The result describes correspondence to the deck signal, not the presence
of a drum onset. No peak is selected for its proximity to the beat grid.
"""
from numbers import Integral

import numpy as np

from .pulse_contribution import _search, _strong


def _fit(recording, template, rate, at_recording, at_template):
    reach, guard = round(.040*rate), round(.00075*rate)
    observations = []
    for before, after in ((4, 10), (4, 16), (12, 12), (24, 24)):
        l, r = round(before*rate/1000), round(after*rate/1000)
        x = recording[at_recording-l-reach:at_recording+r+reach]
        y = template[at_template-l:at_template+r]
        proof = _search(x, y, guard)
        if _strong(proof, .60, .10):
            observations.append(dict(samples=proof["position"]-reach,
                                     width_ms=[before, after], match=proof["match"],
                                     margin=proof["margin"]))
    times = [d["samples"] for d in observations]
    if len(times) < 2 or max(times)-min(times) > 2:
        return None
    return observations


def _directions(source, mixed, rate, centre):
    # The source time is fixed. Search the entire range for the sum.
    forward = _fit(mixed, source, rate, centre, centre)
    if not forward:
        return
    lag = forward[0]["samples"]
    # Fix the observed position on the sum. There is no restriction
    # to a neighbourhood of the winning location on the deck.
    reverse = _fit(source, mixed, rate, centre+lag, centre+lag)
    if not reverse:
        return
    delays = [p["samples"] for p in forward]+[-q["samples"] for q in reverse]
    if max(delays)-min(delays) > 2:
        return
    # A match confined to the shoulders can hide a missing centre.
    # Require positive local support at the measured placement as well.
    # Keep at least 96 stereo frames for a local correlation even at
    # low native rates. At 48 kHz the full span is four milliseconds.
    around = max(48, round(.002*rate))
    a = source[centre-around:centre+around]
    b = mixed[centre+lag-around:centre+lag+around]
    aa, bb = float(np.sum(a*a)), float(np.sum(b*b))
    if min(aa, bb) < len(a)*1.e-11:
        return
    local = float(np.sum(a*b)/np.sqrt(aa*bb))
    if local < .6:
        return
    return dict(centre_correlation=local, observations=delays, delay_samples=lag, forward=forward, reverse=reverse)


def _challenge(source, other, mixed, rate, centre):
    base = _directions(source, mixed, rate, centre)
    if not base:
        return
    trials = {}
    lag = base["delay_samples"]
    valid = True

    def observe(label, audio, anchor, want, *, swap=False):
        nonlocal valid
        # Hold the unchanged signal fixed, so the trial follows the very
        # same excerpt when moving either recording independently.
        pair = (audio, anchor) if swap else (anchor, audio)
        result = _directions(*pair, rate, centre)
        delays = [(-v if swap else v) for v in result["observations"]] if result else []
        trials[label] = delays
        if want is None:
            valid &= not delays
        else:
            valid &= bool(delays) and max(abs(t-want) for t in delays) <= 2

    observe("other_only", other, source, None)
    observe("opposite_polarity", -other, source, None)
    observe("silence", np.zeros_like(mixed), source, None)
    muted = mixed.copy()
    radius = round(.003*rate)
    muted[centre+lag-radius:centre+lag+radius] = 0.
    observe("muted_centre", muted, source, None)
    for seconds in (.0005, .017):
        n = round(rate*seconds)
        for offset in (-n, n):
            observe(f"sum_{offset}", np.roll(mixed, offset, axis=0), source, lag+offset)
            observe(f"deck_{offset}", mixed, np.roll(source, offset, axis=0), lag-offset, swap=True)
    return dict(base, trials=trials, supported=valid)


def _difference_position(mixed, decks, at, rate, order):
    """Measure delay in samples and challenge it with displaced and absent audio."""
    if (not isinstance(rate, Integral) or not 16000 <= rate <= 192000
            or not isinstance(at, Integral) or isinstance(at, bool) or len(decks) != 2):
        raise ValueError("Invalid sample rate, track count or position")
    rate, at = int(rate), int(at)
    source = [np.asarray(x) for x in (mixed, *decks)]
    m = source[0]
    if (m.ndim != 2 or m.shape[1] != 2 or not 0 <= at < len(m)
            or any(t.shape != m.shape or t.dtype.kind != "f" for t in source)):
        raise ValueError("Expected three equal floating-point stereo views")
    width = round(.134*rate)+3
    result = dict(advisory_only=True, frame=at, sample_rate=rate, tail=None, head=None)
    if at < width or at+width > len(m):
        return dict(result, status="incomplete_context", supported=[])
    if not all(np.isfinite(t[at-width:at+width]).all() for t in source):
        raise ValueError("Non-finite audio near the observation")
    group = [np.diff(t[at-width:at+width].astype(np.float64), n=order, axis=0) for t in source]
    m, left, right = group
    result["tail"] = _challenge(left, right, m, rate, width-1)
    result["head"] = _challenge(right, left, m, rate, width-1)
    supported = [k for k in ("tail", "head") if result[k] and result[k]["supported"]]
    return dict(result, status="observed" if supported else "unresolved", supported=supported)


def curvature_position(mixed, decks, at, rate):
    """Check correspondence and controls using the second difference."""
    return _difference_position(mixed, decks, at, rate, 2)


def _other_scales(mixed, source, at, rate, lag):
    """Require the centre and strongest local peak at all three orders."""
    out = []
    radius = max(48, round(rate*.002))
    reach = round(.04*rate)
    for order in (1, 2, 3):
        def difference(audio, lo, hi):
            return np.diff(audio[lo-order//2:hi+(order+1)//2].astype("f8"), n=order, axis=0)

        x = difference(source, at-radius, at+radius)
        y = difference(mixed, at+lag-radius, at+lag+radius)
        aa, bb = float(np.sum(x*x)), float(np.sum(y*y))
        if min(aa, bb) < len(x)*1.e-11:
            return []
        score = float(np.sum(x*y)/np.sqrt(aa*bb))
        if score < .60:
            return []
        # Identical pre/post lengths prevent either flank from dominating
        # on a note with several competing cycles. Require both durations.
        for duration in (.012, .024):
            extent = round(rate*duration)
            first, last = at-extent, at+extent
            template = difference(source, first, last)
            span = difference(mixed, first-reach, last+reach)
            rival = _search(span, template, round(rate*.00075))
            if (not rival or rival["match"] < .60
                    or abs(rival["position"]-reach-lag) > 2):
                return []
            out.append(dict(order=order, centre=score, lag=rival["position"]-reach,
                            radius_samples=extent, match=rival["match"], margin=rival["margin"]))
    return out


def multiscale_position(mixed, decks, at, rate):
    """Cross-check a near-periodic match independently of the beat clock.

    A single difference order must pass every displacement and absence
    control. The local peak may have a close rival at the other orders,
    but all three must agree on the delay and support the central sound.
    """
    attempts = [_difference_position(mixed, decks, at, rate, n) for n in (1, 2, 3)]
    result = dict(advisory_only=True, frame=int(at), sample_rate=int(rate),
                  attempts=attempts, supported=[], tail=None, head=None)
    if attempts[0]["status"] == "incomplete_context":
        return dict(result, status="incomplete_context")
    for role, src in zip(("tail", "head"), decks):
        orders = [i for i, t in enumerate(attempts) if role in t["supported"]]
        if not orders:
            continue
        delays = [d for t in attempts if t[role] for d in t[role]["observations"]]
        lag = attempts[orders[0]][role]["delay_samples"]
        local = _other_scales(np.asarray(mixed), np.asarray(src), int(at), int(rate), lag)
        delays.extend(val["lag"] for val in local)
        if len(local) == 6 and max(delays)-min(delays) <= 2:
            result[role] = dict(delay_samples=lag, observations=delays,
                                orders=[n+1 for n in orders], scales=local)
            result["supported"].append(role)
    return dict(result, status="observed" if result["supported"] else "unresolved")
