"""Cross-check a masked position by fitting both stereo excerpts to a sum.

This is a measurement of waveform correspondence. Neither an onset detector
nor a substitute for the independent attack and final mix checks.
"""
from __future__ import annotations

from numbers import Integral

import numpy as np
from scipy.signal import correlate


def _dot(x, y):
    return sum(correlate(a, b, mode="valid", method="fft") for a, b in zip(x.T, y.T))


def _energy(x, size):
    p = np.r_[0., np.sum(x*x, axis=1).cumsum()]
    return np.maximum(p[size:]-p[:-size], 0.)


def _search(signal, reference, guard, *, nuisance=None):
    """Normalized correlation, optionally after projecting out a third signal."""
    power = _energy(signal, len(reference))
    strength = float(np.sum(reference**2))
    dots = _dot(signal, reference)
    ref_energy = strength
    original = power
    if nuisance is not None:
        norm = float(np.sum(nuisance**2))
        if norm <= 1.e-12:
            return
        projection = np.sum(reference*nuisance)/norm
        ref_energy = float(np.sum((reference-projection*nuisance)**2))
        other = _dot(signal, nuisance)
        dots -= projection*other
        power = original-other**2/norm
    if ref_energy <= max(.03*strength, len(reference)*1.e-13):
        return
    valid = power > np.maximum(.05*original, len(reference)*1.e-13)
    if not valid.any():
        return
    score = np.where(valid, dots/np.sqrt(np.maximum(power*ref_energy, 1.e-30)), -1.)
    at = int(np.argmax(score))
    if at < guard or at >= len(score)-guard:
        return
    rival = np.max(score[np.abs(np.arange(len(score))-at) > guard], initial=0.)
    return dict(position=at, match=min(1., float(score[at])),
                margin=float(score[at]-rival), retained=ref_energy/strength)


def _strong(hit, peak, margin):
    return hit and hit["match"] > peak and hit["margin"] > margin


def _observe(t, source, other, mixed, rate):
    def frames(ms):
        return round(rate*ms/1000)

    def rise(audio, i, j):
        return np.diff(audio[i:j].astype(np.float64), axis=0)

    reach, guard = frames(40), frames(.75)
    widths = [(frames(4), frames(10)), (frames(4), frames(16))]
    # First locate the other deck with two different neighborhoods. The
    # nuisance delay is free to move anywhere within the search range.
    placements = []
    for before, after in ((12, 32), (25, 40)):
        lo, hi = t-frames(before), t+frames(after)
        patch = rise(mixed, lo, hi)
        span = rise(other, lo-reach, hi+reach)
        ref = _search(span, patch, guard)
        if not _strong(ref, .40, .10):
            return
        placements.append(reach-ref["position"])
    if abs(placements[0]-placements[1]) > 2:
        return
    lag = placements[0]
    # Fit one non-negative gain on the larger neighborhood. No target
    # audio or requested target lag participates in this subtraction.
    base = t-frames(4)-reach
    end = t+frames(16)+reach
    y = rise(mixed, base, end)
    b = rise(other, base-lag, end-lag)
    gain = float(np.sum(y*b)/max(np.sum(b*b), 1.e-20))
    if gain <= 0.:
        return
    clean = y-gain*b
    times = []
    proofs = []
    for pre, past in widths:
        lo, hi = t-pre, t+past
        target = rise(source, lo, hi)
        span = clean[:len(target)+2*reach]
        direct = _search(span, target, guard)
        if not _strong(direct, .60, .10):
            return
        delay = direct["position"]-reach
        # Independently fix the sum and slide the source. Require an
        # identifiable contribution even after removing the competitor
        # from every placement of the reference as well as from the sum.
        window = rise(mixed, lo, hi)
        others = rise(other, lo-lag, hi-lag)
        reverse = _search(rise(source, lo-reach, hi+reach), window, guard, nuisance=others)
        if not _strong(reverse, .90, .10):
            return
        times.extend([delay, reach-reverse["position"]])
        proofs.append(dict(forward=direct, reverse=reverse))
    if max(times)-min(times) > 2:
        return
    return dict(delay_samples=times[0], observations=times, nuisance_delays=placements,
                gain=gain, comparisons=proofs)


def conditional_position(mixed, decks, at, rate):
    """Provide independent evidence for a position obscured by the other deck."""
    if (not isinstance(rate, Integral) or not 16000 <= rate <= 192000
            or not isinstance(at, Integral) or isinstance(at, bool) or len(decks) != 2):
        raise ValueError("Invalid sample rate, track count or position")
    rate, at = int(rate), int(at)
    source = [np.asarray(x) for x in (mixed, *decks)]
    m, left, right = source
    if (m.ndim != 2 or m.shape[1] != 2 or not 0 <= at < len(m)
            or any(t.shape != m.shape or t.dtype.kind != "f" for t in source)):
        raise ValueError("Expected three equal stereo views")
    pad = round(rate*.1)+4
    result = dict(advisory_only=True, frame=at, sample_rate=rate, tail=None, head=None)
    if at < pad or at+pad > len(m):
        return dict(result, status="incomplete_context")
    if not all(np.isfinite(t[at-pad:at+pad]).all() for t in source):
        raise ValueError("Non-finite audio near the observation")
    result["tail"] = _observe(at, left, right, m, rate)
    result["head"] = _observe(at, right, left, m, rate)
    return dict(result, status="observed" if result["tail"] or result["head"] else "unresolved")


def challenge_position(mixed, decks, at, rate):
    """Check that the result follows real audio shifts and rejects absent sources.

    Each recording moves independently with the queried position held fixed.
    Eligible witnesses still describe a waveform, never the presence of a drum.
    """
    base = conditional_position(mixed, decks, at, rate)
    if base["status"] != "observed":
        return dict(base, trials={}, supported=[])
    at, rate = int(at), int(rate)
    width = round(.1*rate)+4
    shifts = [round(.0005*rate), round(.017*rate)]
    pad = width+max(shifts)
    if at < pad or at+pad > len(mixed):
        return dict(base, trials={}, supported=[], status="incomplete_challenge")

    def part(x, offset=0):
        return np.asarray(x)[at-width-offset:at+width-offset]

    roles = ("tail", "head")
    supported = {k for k in roles if base[k]}
    trials = {}

    def trial(key, mix, a, b, delta):
        z = conditional_position(mix, (a, b), width, rate)
        probes = {tag: z[tag]["observations"] if z[tag] else None for tag in roles}
        trials[key] = probes
        for tag, shift in zip(roles, delta):
            if shift is None:
                if probes[tag]:
                    supported.discard(tag)
            elif tag in supported:
                want = base[tag]["delay_samples"]+shift
                if not probes[tag] or max(abs(v-want) for v in probes[tag]) > 2:
                    supported.discard(tag)

    m, x, y = [part(t) for t in (mixed, *decks)]
    for delta in [d for n in shifts for d in (-n, n)]:
        trial(f"sum_{delta}", part(mixed, delta), x, y, (delta, delta))
        trial(f"tail_{delta}", m, part(decks[0], delta), y, (-delta, 0))
        trial(f"head_{delta}", m, x, part(decks[1], delta), (0, -delta))
    absent = (None, None)
    trial("tail_only", x, x, y, absent)
    trial("head_only", y, x, y, absent)
    trial("repeat_tail", m, x, x, absent)
    trial("repeat_head", m, y, y, absent)
    trial("silence", np.zeros_like(m), x, y, absent)
    return dict(base, trials=trials, supported=[k for k in roles if k in supported])
