"""A signed readback of a source transient in the recorded stereo sum.

Use only the other deck for the interference estimate. Exclude the entire
search area (plus a guard) from estimation; no reference template or target
deck enters the fit. Do not equate a masked measurement with audibility.
The production waveform, exact additive audit and acceptance gates are
untouched.
"""
from __future__ import annotations

from functools import lru_cache
from numbers import Integral

import numpy as np
from scipy.signal import butter

from .derived_audio import derived
from .onset_filters import filter_stereo

from .source_deck_fronts import _match


def _fit(mixed, other, rate):
    """Fit constant and linear gains, excluding ±35 ms from both views."""
    n = len(mixed)//2
    distance = np.arange(-n, n)/n
    active = (abs(np.arange(-n+1, n)) > round(.035*rate))
    active &= abs(np.arange(-n+1, n)) < n-round(.002*rate)
    rhs = np.diff(mixed, axis=0)[active].reshape(-1)
    terms = np.stack((other, other*distance[:, None]), axis=2)
    lhs = np.diff(terms, axis=0)[active].reshape(-1, 2)
    energy = float(np.sum(lhs[:, 0]**2))
    if energy < 1.e-10*len(lhs):
        return
    for degree in (1, 2):
        a = lhs[:, :degree]
        penalty = np.eye(degree)*np.mean(np.sum(a*a, axis=0))*.0005
        penalty[0, 0] *= .02
        coeff = np.linalg.solve(a.T@a+penalty, a.T@rhs)
        # A proposed cancellation must describe the flanks, with a
        # plausible non-inverting gain throughout the excluded interval.
        limit = (.035*rate/n)*abs(coeff[-1]) if degree == 2 else 0.
        if (not .01 <= coeff[0]-limit or not coeff[0]+limit <= 2. or
                np.sum((rhs-a@coeff)**2) >= np.sum(rhs**2)):
            return
        yield [float(v) for v in coeff], mixed-terms[:, :, :degree]@coeff


@lru_cache(maxsize=12)
def _filter(rate):
    return butter(3, 6000., "highpass", fs=rate, output="sos")


def _views(signal, rate):
    def compute():
        return (np.diff(signal, axis=0),
                np.diff(filter_stereo(_filter(rate), signal), axis=0),
                np.diff(signal, n=4, axis=0))
    return derived("attack_views", signal, (rate,), compute)


def _delay(reference, observed, centre, rate, *, extended=False):
    pre, rad, sep = (round(rate*d) for d in (.0007, .025 if extended else .017, .00045))
    rows = []
    for left, right in zip(reference, observed, strict=True):
        probes = []
        for length in (.003, .005, .009):
            begin, end = centre-pre-1, centre+round(rate*length)-1
            template = left[begin:end]
            span = right[begin-rad:end+rad]
            best, score, rival = _match(span, template, sep)
            lag = best-rad
            match = span[best:best+len(template)]
            strong = bool(abs(lag) < rad and score >= .65 and score-rival >= .08
                          and np.mean(template**2) >= 1.e-10 and np.mean(match**2) >= 1.e-10)
            probes.append([int(lag), score, score-rival, strong])
        rows.append(probes)
    return rows


def _votes(probes):
    return [lag for lag, _score, _margin, strong in probes if strong]


def _support(views):
    return sum(len(_votes(v)) >= 2 for v in views) >= 2


def _span(views):
    votes = [lag for view in views for lag in _votes(view)]
    if votes:
        return [min(votes), max(votes)]


def _extract(signal, index, n):
    if (not isinstance(index, Integral) or isinstance(index, bool) or
            not isinstance(signal, np.ndarray) or signal.ndim != 2 or signal.shape[1] != 2 or
            signal.dtype.kind != "f" or not 0 <= index < len(signal)):
        raise ValueError("Expected stereo PCM and its native integer sample clock")
    if n <= index <= len(signal)-n:
        clip = signal[int(index)-n:int(index)+n].astype(float)
        if not np.isfinite(clip).all():
            raise ValueError("Invalid PCM")
        return clip


@lru_cache(maxsize=12)
def _bands(rate):
    # A lower pair covering different frequencies, and a second disjoint
    # pair in case only the high end of a faded-out deck reaches the master.
    return tuple(butter(5, limits, "bandpass", fs=rate, output="sos")
                 for limits in ((600., 2400.), (2600., 5300.), (5400., 8700.), (9800., 14300.)))


def _filtered(signal, rate):
    def compute():
        return tuple(np.diff(filter_stereo(filt, signal), axis=0) for filt in _bands(rate))
    return list(derived("attack_bands", signal, (rate,), compute))


def _full_band(row):
    return all(good and score >= .70 and margin >= .12 for _, score, margin, good in row)


def _independent_bands(x, mix, opposite, residues, result, centre, rate, *, extended=False):
    """Test a faded deck whose remaining frequencies vary with the EQ.

    Keep the same energy floor in every band. Require all three window
    lengths with both fits; a single lucky peak cannot qualify. Any clear
    opposing estimate, even in a band not used, still vetoes the result.
    """
    refs = _filtered(x, rate)

    def probes(z):
        return _delay(refs, _filtered(z, rate), centre, rate, extended=extended)

    raw, rival = probes(mix), probes(opposite)
    bands = [probes(v) for v in residues]
    band_audit = dict(direct=raw, rival=rival, models=bands)
    result = dict(result, bands=band_audit)
    if any(len(_votes(view)) >= 2 for view in rival):
        return dict(result, status="indistinguishable")
    views = result["direct"]+raw
    for model, extra in zip(result["models"], bands, strict=True):
        views += model["probes"]+extra
    span = _span(views)
    if span and (span[1]-span[0])*4000 > rate:
        return dict(result, status="conflict")
    good = [i for i in range(len(refs)) if all(_full_band(b[i]) for b in bands)]
    if len(good) < 2:
        return result
    return dict(result, status="masked_bands", range=span, qualifying_bands=good)

def measure(source, master, other, frame, centre, rate, *, extended=False):
    """Compare two direct views or two independent spectral views per residual.

    The return range is relative to centre, signed positive for late audio.
    Never choose one valid peak by proximity to centre or a saved measurement.
    """
    if (not isinstance(rate, Integral) or isinstance(rate, bool) or
            not 16000 <= rate <= 192000 or len(master) != len(other)):
        raise ValueError("Provide a common rate and identical output lengths")
    rate = int(rate)
    n = round(rate*.097)
    x = _extract(source, frame, n)
    mix = _extract(master, centre, n)
    opposite = _extract(other, centre, n)
    result = dict(advisory_only=True, range=None, status="edge")
    if x is None or mix is None or opposite is None:
        return result
    ref = _views(x, rate)
    direct = _delay(ref, _views(mix, rate), n, rate, extended=extended)
    rival = _delay(ref, _views(opposite, rate), n, rate, extended=extended)
    fits, residues = [], []
    for coeff, residual in _fit(mix, opposite, rate):
        residues.append(residual)
        fits.append(dict(gain=coeff, probes=_delay(ref, _views(residual, rate), n, rate, extended=extended)))
    result.update(direct=direct, rival=rival, models=fits)
    if any(len(_votes(v)) >= 2 for v in rival):
        return dict(result, status="indistinguishable")
    direct_hit = _support(direct)
    masked_hit = len(fits) == 2 and all(_support(f["probes"]) for f in fits)
    votes = _span(direct+[v for model in fits for v in model["probes"]])
    if votes and (votes[1]-votes[0])*4000 > rate:
        return dict(result, status="conflict")
    if not direct_hit and not masked_hit:
        missing = dict(result, status="insufficient")
        if rate >= 32000 and len(fits) == 2:
            return _independent_bands(x, mix, opposite, residues, missing, n, rate, extended=extended)
        return missing
    return dict(result, status="direct" if direct_hit else "masked", range=votes)


def audit(source, master, other, frame, centre, rate):
    """Repeat blind searches with displaced centres. Keep dropped observations.

    Nulls are observations of the other deck alone at two gain schedules.
    A failure keeps its individual probes; it never grants release clearance.
    """
    base = measure(source, master, other, frame, centre, rate)
    bounds = [] if base["range"] is None else list(base["range"])
    trials, absent = [], []
    for seconds in (-.010375, .010375, -.0005, .0005):
        delta = round(rate*seconds)
        at = int(centre)+delta
        if not 0 <= at < len(master):
            trials.append([delta, "edge", None])
            continue
        moved = measure(source, master, other, frame, at, rate)
        relative = moved["range"]
        if relative is not None:
            relative = [lag+delta for lag in relative]
            bounds.extend(relative)
        trials.append([delta, moved["status"], relative])
    if base["status"] != "edge":
        n = round(.097*rate)
        clip = _extract(other, centre, n)
        for sweep in (1., np.linspace(.60, .88, len(clip))[:, None]):
            null = measure(source, sweep*clip, clip, frame, n, rate)
            absent.append([null["status"], null["range"]])
    stable = (len(bounds) == 10 and (max(bounds)-min(bounds))*4000 <= rate
              and len(absent) == 2 and all(r[1] is None for r in absent))
    return dict(advisory_only=True, estimate=base, trials=trials, negatives=absent,
                stable_range=[min(bounds), max(bounds)] if stable else None)
