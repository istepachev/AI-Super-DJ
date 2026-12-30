"""Measure relative timing of buried, repeating stereo material.

A continuous texture can carry a measured interval even where there is
no drum or sharp onset. Keep this evidence separate. A match never
supplies a start time, changes a grid or certifies a beat.
"""
from __future__ import annotations

from numbers import Integral

import numpy as np
from scipy import fft


# Independent durations, left margins and spectral bounds. All six
# signed searches must agree for a central interval. The flank searches
# distinguish a continuous sound from a short recurring patch.
_CENTRE = ((-32, 64, 18000), (-24, 42, 14500), (-20, 52, 10000))
_FLANKS = ((-90, -10, 18000), (10, 90, 18000))


def _unit_spectrum(z, n):
    spec = fft.rfft(z, n, axis=1, workers=1)
    power = np.sum(abs(spec)**2, axis=2, keepdims=True)
    # Downweight the spectral floor of a dominant sinusoid.
    return spec / np.sqrt(power+1.e-8*power.max(axis=1, keepdims=True)+1.e-12)


def _match(a, b, bounds, reach, rate):
    """Signed linear cross power across both channels over the entire search."""
    lo, hi, band = bounds
    i, j = a.shape[1]//2, b.shape[1]//2
    left, right = round(rate*lo/1000), round(rate*hi/1000)
    x = a[:, i+left:i+right].copy()
    y = b[:, j+left-reach:j+right+reach].copy()
    ramp = round(.003*rate)
    fade = (.5-.5*np.cos(np.linspace(0, np.pi, ramp)))[None, :, None]
    for v in x, y:
        v[:, :ramp] *= fade
        v[:, -ramp:] *= fade[:, ::-1]
    n = fft.next_fast_len(y.shape[1], real=True)
    cross = np.sum(_unit_spectrum(x, n).conj()*_unit_spectrum(y, n), axis=2)
    bins = fft.rfftfreq(n, 1/rate)
    cross[:, (bins < 300) | (bins > min(.46*rate, band))] = 0.
    score = fft.irfft(cross, n, axis=1, workers=1)[:, :2*reach+1]
    scale = score.std(axis=1)+1.e-12
    j = score.argmax(axis=1)
    peak = score[np.arange(len(x)), j]
    score[np.abs(np.arange(score.shape[1])-j[:, None])*4000 <= rate] = -np.inf
    return np.stack((j-reach, peak/scale, (peak-score.max(axis=1))/scale, peak), axis=-1)


def _probe(left, right, cuts, reach, rate):
    measurements = []
    for bounds in cuts:
        forward = _match(left, right, bounds, reach, rate)
        reverse = _match(right, left, bounds, reach, rate)
        reverse[:, 0] *= -1
        measurements.extend((forward, reverse))
    for group in np.stack(measurements, axis=1):
        lags = group[:, 0].astype(int).tolist()
        z, gap, peak = group[:, 1:].min(axis=0)
        if (z >= 5 and gap >= 1.2 and peak >= .02 and max(map(abs, lags)) < reach
                and (max(lags)-min(lags))*4000 <= rate):
            yield dict(lags=lags, min_z=float(z), min_gap_sigma=float(gap), min_peak=float(peak))
        else:
            yield None


def _usable(tape, rate):
    """Reject clicks, dropouts, and almost entirely periodic references."""
    length = round(.04*rate)
    middle = tape.shape[1]//2
    raw = tape[:, middle-length:middle+length]
    power = np.sum(raw**2, axis=-1)
    span = power.sum(axis=-1)**2/np.maximum(np.sum(power**2, axis=-1), 1.e-24)
    # For every plausible period, compare the non-circular overlap alone.
    # A nearly perfect carrier can leave a unique numerical peak in one band.
    n = fft.next_fast_len(2*raw.shape[1], real=True)
    spec = fft.rfft(raw, n=n, axis=1, workers=1)
    corr = fft.irfft(np.sum(abs(spec)**2, axis=-1), n=n, axis=1, workers=1)
    sums = np.cumsum(np.pad(power, ((0, 0), (1, 0))), axis=1)
    lags = np.arange(round(.0005*rate), length+1)
    denom = np.sqrt(np.maximum(sums[:, -lags-1]*(sums[:, -1:]-sums[:, lags]), 1.e-24))
    alias = np.max(corr[:, lags]/denom, axis=-1)
    return (span > .001*rate) & (alias < .97) & (power.mean(axis=-1) > 1.e-10)


def _controls(a, b, hits, rate, reach):
    """Move either recording. Demand new measurements at the signed lags.

    A 500-µs control must also reject the old lag regardless of rounding.
    A reversed passage or an unrelated spectrum-matched surrogate must not
    supply a correspondence. Return insufficient support as a failed check.
    """
    shifted = []
    for side in (-1, 1):  # Moving the earlier recording changes the sign.
        for delta in (-.017, .017, -.0005, .0005):
            n = round(rate*delta)
            left, right = a, b
            # Recenter raw tape from the larger margin without wrapping.
            if side < 0:
                left = _recenter(a, n, rate)
            else:
                right = _recenter(b, n, rate)
            replies = list(_probe(left, right, _CENTRE, reach, rate))
            shifted.append((side, n, replies))
    # A common phase rotation of the channels preserves stereo cross power.
    rng = np.random.default_rng(1287)
    freq = fft.rfft(b, axis=1, workers=1)
    angles = rng.uniform(-np.pi, np.pi, (1, freq.shape[1], 1))
    angles[:, (0, -1)] = 0.
    decoy = fft.irfft(freq * np.exp(1j*angles), n=b.shape[1], axis=1, workers=1)
    reversed_phase = list(_probe(a, b[:, ::-1], _CENTRE, reach, rate))
    surrogate = list(_probe(a, decoy, _CENTRE, reach, rate))
    for k, hit in enumerate(hits):
        original = hit["lags"]
        observed = original[:]
        actual = []
        rejected = []
        for side, n, responses in shifted:
            p = responses[k]
            lag = p["lags"] if p else []
            observed.extend(t-side*n for t in lag)
            if not lag or any(abs(t-previous)*4000 <= rate for t in lag for previous in original):
                rejected.append([side, n])
            actual.append([side, n, lag])
        confusion = bool(reversed_phase[k] or surrogate[k])
        yield dict(passed=not confusion and not rejected and (max(observed)-min(observed))*4000 <= rate,
                   bounds=[min(observed), max(observed)], displaced=actual, failed_shifts=rejected,
                   reversed_match=bool(reversed_phase[k]), surrogate_match=bool(surrogate[k]))


def _recenter(tape, n, rate):
    margin = round(.017*rate)
    return tape[:, margin-n:tape.shape[1]-margin-n]


def _batches(source, q, pairs, rate, reach, radius, verify):
    batch = min(16, 768000//rate)
    offset = np.arange(-radius, radius)
    for start in range(0, len(pairs), batch):
        group = pairs[start:start+batch]
        i, k = np.asarray(group).T
        a, b = [source[q[t, None]+offset].astype(float) for t in (i, k)]
        for tape in (a, b):
            if not np.isfinite(tape).all():
                raise ValueError("Non-finite stereo samples")
        valid = _usable(a, rate) & _usable(b, rate)
        matches = list(_probe(a, b, _CENTRE, reach, rate))
        good = [i for i, hit in enumerate(matches) if hit and valid[i]]
        if not good:
            continue
        checks = (_controls(a[good], b[good], [matches[i] for i in good], rate, reach)
                  if verify else [None]*len(good))
        fronts = _probe(a[good], b[good], _FLANKS[:1], reach, rate)
        tails = _probe(a[good], b[good], _FLANKS[1:], reach, rate)
        for pos, front, tail, check in zip(good, fronts, tails, checks, strict=True):
            first, second = group[pos]
            proof = matches[pos]
            offsets = [k for p in (proof, front, tail) if p for k in p["lags"]]
            conflict = (max(offsets)-min(offsets))*4000 > rate
            label = ("conflict" if conflict else
                     "continuous" if front and tail else "local")
            lag = sorted(proof["lags"])[len(proof["lags"])//2]
            valid_control = not verify or check["passed"]
            if not valid_control and not conflict:
                label = "not_repeated"
            yield dict(first=first, second=second, status=label,
                       guide_gap=int(q[second]-q[first]),
                       lag=lag if valid_control and not conflict else None,
                       centre=proof, before=front, after=tail, controls=check)


def repeated_phase(source, quarter_guides, rate, *, beats_per_bar, verify=False, examine=None):
    """Compare like subdivisions. Supply one guide per beat, no end marker.

    Search a full ±67 ms in each direction without a prior on the lag.
    A periodic clock schedules comparisons only. Preserve disagreements
    between the lead, the body and the decay as conflicts.
    """
    if (type(verify) is not bool or not isinstance(rate, Integral) or not 16000 <= rate <= 192000
            or not isinstance(beats_per_bar, Integral) or beats_per_bar not in (3, 4)
            or not isinstance(source, np.ndarray) or source.ndim != 2 or source.shape[1] != 2
            or source.dtype.kind != "f"):
        raise ValueError("Invalid stereo, rate or meter")
    rate, meter = int(rate), int(beats_per_bar)
    q = np.asarray(quarter_guides)
    if (q.ndim != 1 or q.dtype.kind not in "iu" or not len(q) or np.any(q < 0)
            or np.any(q >= len(source)) or np.any(np.diff(q.astype(np.int64)) < .24*rate)):
        raise ValueError("Invalid quarter guides")
    q = q.astype(np.int64)
    try:
        selected = set(range(len(q))) if examine is None else set(examine)
    except TypeError as exc:
        raise ValueError("Invalid selected beat") from exc
    if any(not isinstance(i, Integral) or isinstance(i, bool) or not 0 <= i < len(q)
           for i in selected):
        raise ValueError("Invalid selected beat")
    reach = round(.067*rate)
    radius = reach+round(.090*rate)+(round(.017*rate) if verify else 0)
    step = 2 if meter == 4 else 3
    pairs = [(i, k) for i in range(len(q)) if q[i] >= radius
             for k in range(i+step, min(len(q), i+8*meter+1), step)
             if q[k]+radius <= len(source) and (i in selected or k in selected)]
    links = list(_batches(source, q, pairs, rate, reach, radius, verify))
    return dict(advisory_only=True, verified_controls=verify, examined=len(pairs), links=links,
                scope="signed relative phase, no onset or drum classification")
