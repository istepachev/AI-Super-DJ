"""An extra stereo check when equalization masks an attack on the master.

Learn *only* the other deck's gain from the flanks, before looking at
the reference signal. Filter each flank separately to keep the middle
out of the regressions, even with zero-phase filters. All older conflicts
and rival vetoes take precedence over a new measurement.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.signal import butter

from .derived_audio import derived
from .onset_filters import filter_stereo

from . import attack_readback as rb


@lru_cache(maxsize=12)
def _crossovers(rate):
    return tuple(butter(4, hz, fs=rate, output="sos") for hz in (180., 3500.))


def _parts(track, rate):
    def compute():
        low, high = [filter_stereo(sos, track) for sos in _crossovers(rate)]
        return np.stack((low, high-low, track-high), axis=-1)
    return derived("attack_parts", track, (rate,), compute)


def _fit(mixed, rival, rate):
    """Fit the three overlapping filter responses at once, removing mutual bias."""
    n = len(mixed)//2
    distance = np.arange(-n, n)/n
    guard, trim = round(.035*rate), round(.006*rate)
    left, right = slice(0, n-guard), slice(n+guard+1, 2*n)
    inside = slice(trim, -trim)
    times = np.r_[distance[left][inside], distance[right][inside]]
    x = np.concatenate([_parts(rival[k], rate)[inside] for k in (left, right)])
    b = np.concatenate([mixed[k][inside] for k in (left, right)]).ravel()
    if min(np.mean(x*x, axis=(0, 1))) < 1.e-10 or np.mean(b*b) < 1.e-10:
        return
    split = _parts(rival, rate)
    trials = []
    for order in (1, 2):
        terms = np.concatenate([x*times[:, None, None]**k for k in range(order)], axis=2)
        a = terms.reshape(-1, 3*order)
        gram = a.T@a
        if np.linalg.cond(gram) > 1.e6:
            return
        penalty = .0005*np.diag(gram).copy()
        penalty[:3] *= .02
        coeff = np.linalg.solve(gram+np.diag(penalty), a.T@b)
        span = np.zeros(3) if order == 1 else guard/n*np.abs(coeff[-3:])
        loss = float(np.sum((b-a@coeff)**2)/np.sum(b**2))
        if (min(coeff[:3]-span) < .01 or max(coeff[:3]+span) > 2. or not loss < 1.):
            return
        curve = np.polynomial.polynomial.polyval(distance, coeff.reshape(order, 3))
        estimate = np.sum(split*curve.T[:, None, :], axis=2)
        trials.append((dict(gains=coeff.reshape(order, 3).tolist(), remaining_power=loss),
                       mixed-estimate))
    return trials

def _observe(source, master, other, frame, centre, rate, *, extended=False):
    base = rb.measure(source, master, other, frame, centre, rate, extended=extended)
    if base["status"] != "insufficient" or rate < 32000:
        return base
    n = round(.097*rate)
    x, y, z = (rb._extract(signal, clock, n) for signal, clock in
               ((source, frame), (master, centre), (other, centre)))
    models = _fit(y, z, rate)
    if not models:
        return base
    wide, bands = rb._views(x, rate), rb._filtered(x, rate)
    original = base.get("bands")
    if original is None:
        original = dict(direct=rb._delay(bands, rb._filtered(y, rate), n, rate, extended=extended),
                        rival=rb._delay(bands, rb._filtered(z, rate), n, rate, extended=extended), models=[])
    if any(len(rb._votes(view)) >= 2 for view in original["rival"]):
        return dict(base, status="indistinguishable")
    votes = base["direct"]+original["direct"]
    votes += [v for m in base["models"] for v in m["probes"]]
    votes += [v for model in original["models"] for v in model]
    results = []
    for gains, residual in models:
        raw = rb._delay(wide, rb._views(residual, rate), n, rate, extended=extended)
        extra = rb._delay(bands, rb._filtered(residual, rate), n, rate, extended=extended)
        results.append(dict(gains=gains, wide=raw, bands=extra))
        votes.extend(raw+extra)
    report = dict(base, equalized=results)
    span = rb._span(votes)
    if span and (span[1]-span[0])*4000 > rate:
        return dict(report, status="conflict")
    if all(rb._support(m["wide"]) for m in results):
        return dict(report, status="equalized", range=span)
    support = [i for i in range(len(bands))
               if all(rb._full_band(m["bands"][i]) for m in results)]
    if len(support) < 2:
        return report
    return dict(report, status="equalized_bands", range=span, qualifying_bands=support)


def _negative_views(clip, rate):
    t = np.linspace(0, 1, len(clip))[:, None]
    yield clip
    yield (.60+.28*t)*clip
    if rate >= 32000:
        low, middle, high = np.moveaxis(_parts(clip, rate), -1, 0)
        yield .12*low+.75*middle+high
        yield (.94-.50*t)*low+(.50+.23*t)*middle+(.08+.60*t)*high


def recheck_sum(source, master, other, frame, centre, rate, *, extended=False):
    """Require five signed reads and four absent-deck tests. Keep all probes."""
    observations, negatives, bounds = [], [], []
    for sec in (0., -.010375, .010375, -.0005, .0005):
        delta = round(rate*sec)
        pos = centre+delta
        item = (_observe(source, master, other, frame, pos, rate, extended=extended)
                if delta == 0 or 0 <= pos < len(master) else dict(range=None, status="edge"))
        readings = item["range"]
        if readings is not None:
            readings = [v+delta for v in readings]
            bounds.extend(readings)
        observations.append(dict(delta=delta, signed=readings, probe=item))
    n = round(.097*rate)
    clip = rb._extract(other, centre, n)
    if clip is not None:
        for missing in _negative_views(clip, rate):
            test = _observe(source, missing, clip, frame, n, rate, extended=extended)
            negatives.append([test["status"], test["range"]])
    accepted = (rate >= 32000 and len(bounds) == 10 and (max(bounds)-min(bounds))*4000 <= rate
                and len(negatives) == 4 and all(span is None for _, span in negatives))
    return dict(advisory_only=True, observations=observations, negatives=negatives,
                stable_range=[min(bounds), max(bounds)] if accepted else None)
