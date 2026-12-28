"""Identify a higher, quiet stroke while the preceding bass is decaying.

Only adjacent, individually measured attacks are considered. Remove the
local smooth component from the fit and its derivatives, *not* from the
output. Estimate a possible additional sustained partial strictly before
the search. Require the recorded stereo front in two different views.
"""
from functools import lru_cache

import numpy as np

from .pulse_detail import _fit
from .pulse_foreground import _contrast
from .pulse_masked import _confirm
from .review_percussion import _check_inputs


@lru_cache(maxsize=6)
def _background(length, order):
    t = np.linspace(-1., 1., length)
    matrix = np.polynomial.legendre.legvander(t, order)
    return np.linalg.qr(matrix, mode='reduced')[0]


def _background_tone(x, at, rate, t, q):
    base = x[at-round(.022*rate):at-round(.0037*rate)].astype(float)
    axes = _background(len(base), 26)
    bed = base-axes@(axes.T@base)
    power = (abs(np.fft.rfft(bed, axis=0, n=rate//5))**2).sum(axis=1)
    k = int(np.argmax(power))
    if k < 112 or k >= len(power)-1 or power[k-15:k+16].sum() < .25*power.sum():
        return q
    left, peak, right = power[k-1:k+2]
    curvature = left-2*peak+right
    if curvature >= 0.:
        return q
    shift = .5*(left-right)/curvature
    phase = .005*(k+shift)*t*2*np.pi
    extra = np.column_stack([np.sin(phase), np.cos(phase)])
    independent = extra-q@(q.T@extra)
    if np.linalg.norm(independent) < .1:
        return q
    orthogonal = np.linalg.qr(independent, mode='reduced')[0]
    return np.column_stack([q, orthogonal])


def _partial(samples, t, q, freq):
    phase = t*freq
    unit = np.column_stack([np.sin(phase), np.cos(phase)])
    samples = samples/np.sqrt(np.mean(samples*samples))
    losses = []
    for rise in (.27, .95, 2., 3.2, 4.6):
        for centre in (-.65, .20, .95):
            begin = centre-.5*rise
            shape = np.clip((t-begin)/rise, 0., 1.)*np.exp(-.06*t)
            basis = unit*shape[:, None]
            basis -= q@(q.T@basis)
            try:
                weights = np.linalg.solve(basis.T@basis, basis.T@samples)
            except np.linalg.LinAlgError:
                return None
            cost = np.mean((basis@weights-samples)**2)
            losses.append((cost, [*weights, freq, .0, .06, begin, rise]))
    cost, x0 = min(losses, key=lambda p:p[0])
    if cost > .24 or max(abs(np.array(x0[:2]))) > 10:
        return None
    low = [-12., -12., freq-.65, -.06, -.03, -3.75, .04]
    high = [12., 12., freq+.65, .06, .50, 2.0, 6.]
    res = _fit(samples, t, x0, background=q, bounds=(low, high))
    if not res.success or not np.isfinite(res.x).all():
        return None
    _, _, f, slope, decay, begin, rise = res.x
    error = np.sqrt(np.mean(res.fun**2))
    if (error > .045 or not .014 <= decay <= .30 or not .12 <= rise <= 5.0
            or not -3.2 <= begin <= 1.3):
        return None
    try:
        var = np.linalg.inv(res.jac.T@res.jac)[5,5]
    except np.linalg.LinAlgError:
        return None
    if not var > 0:
        return None
    se = np.sqrt(var)*error
    if not se < .025:
        return None
    return dict(begin_ms=float(begin), sensitivity_us=float(se*1000),
                hz=float(f*1000/(2*np.pi)), drift=float(slope),
                rise_ms=float(rise), decay=float(decay), error=float(error))


def _overtone(x, at, rate):
    left, right = -round(.006*rate), round(.010*rate)
    t = np.arange(left, right)*1000./rate
    patch = x[at+left:at+right].astype(float)
    q = _background_tone(x, at, rate, t, _background(len(t), 22))
    residual = patch-q@(q.T@patch)
    val, vec = np.linalg.eigh(residual.T@residual)
    if val[-1] < max(len(t)*1.e-5, val[0]*4):
        return None
    samples = residual@vec[:, -1]
    power = abs(np.fft.rfft(samples, n=rate//10))**2
    peak = int(np.argmax(power))
    if (not 55 <= peak <= min(760, .043*rate) or
            power[peak-17:peak+18].sum() < .72*power.sum()):
        return None
    return _partial(samples, t, q, peak*.01*2*np.pi)


def _joint(x, y, at, rate):
    b = _overtone(y, at, rate)
    if b is None:
        return None
    a = _overtone(x, at, rate)
    if (a is None or abs(a["begin_ms"]-b["begin_ms"]) > .050
            or abs(a["rise_ms"]-b["rise_ms"]) > .10
            or abs(a["hz"]-b["hz"]) > 6
            or abs(a["decay"]-b["decay"]) > .008
            or abs(a["drift"]-b["drift"]) > .004):
        return None
    weights = [1/max(2., f["sensitivity_us"])**2 for f in (a,b)]
    onset = np.average([a["begin_ms"], b["begin_ms"]], weights=weights)
    frame = int(at+round(onset*rate/1000)+1)
    support = _confirm(x, y, frame, rate)
    if len(support) < 2:
        return None
    return frame, dict(source=a, layer=b, support=support)


def _high_rise(x, y, frame, rate, hz):
    """A softer upper tone can rise even when total energy is falling."""
    from scipy.signal import butter, sosfilt
    from .pulse_foreground import _correlation

    band = (max(250., .62*hz), min(.45*rate, 1.7*hz))
    filt = butter(4, band, fs=rate, output="sos", btype="bandpass")
    before = round(.018*rate)
    signals = [sosfilt(filt, s[frame-before:frame+round(.006*rate)].astype(float), axis=0)
               for s in (x, y)]
    scores = []
    for dt in (.003, .005):
        win = round(dt*rate)
        early = [v[before-win:before] for v in signals]
        late = [v[before:before+win] for v in signals]
        gain = min(np.mean(u*u)/max(1.e-11, np.mean(v*v)) for u,v in zip(late, early))
        corr = _correlation(*late)
        if gain < 20 or corr < .97 or any(np.mean(z*z) < 1.e-5 for z in late):
            return None
        scores.append(dict(gain=float(gain), correlation=float(corr)))
    return scores


def _short_gap(x, y, frame, rate):
    from .pulse_foreground import _slope_rise
    # At this spacing an extra lobe of the previous hit is not sufficient.
    # Both slopes must rise independently on both time scales.
    return _slope_rise(x, y, frame, rate, gain=10.)


def _sharp(x, y, at, rate):
    """Look for a discontinuous upper stroke over an ongoing lower tone."""
    from .pulse_foreground import _tonal

    observations = [_tonal(x, y, at, rate, upper=other) for other in (False, True)]
    if any(not hit or hit[1]["stereo_correlation"] < .98
           or hit[1]["spread_samples"] > .00005*rate for hit in observations):
        return None
    frame = observations[0][0]
    if (abs(observations[1][0]-frame) > .00005*rate
            or not _short_gap(x, y, frame, rate)):
        return None
    support = _confirm(x, y, frame, rate)
    if len(support) < 2 or min(v["min_correlation"] for v in support.values()) < .90:
        return None
    return frame, dict(support=support, crossings=[
        [int(c-frame) for c in item[1]["crossings"]] for item in observations])


def recover_overlaps(source, drums, events, rate, *, drum_start=0):
    """Independent front after a nearby event. No chaining or inferred hits."""
    if (not isinstance(drum_start, (int, np.integer)) or drum_start < 0 or
            drum_start+len(drums) > len(source)):
        raise ValueError("Invalid start of percussion layer")
    q = _check_inputs(source, [u["guide"] for u in events], rate, fast=True)
    ticks = _check_inputs(drums, q-drum_start, rate, fast=True)
    x = source[drum_start:drum_start+len(drums)]
    out = list(events)
    eligible = ("local_prediction", "short_prediction", "upper_prediction",
                "masked_waveform", "verified_ramp")
    for i, row in enumerate(events):
        event = row.get("event")
        if (row["slot"] != i or (event and
                row.get("frame") != int(q[i])+event["offset"])):
            raise ValueError("Inconsistent attack or guide")
        if (i == 0 or row.get("manual") or row.get("locked") or row.get("clipped")
                or (event and (row["reason"] not in eligible
                               or row["reason"] != event["method"]))
                or (not event and row.get("frame") is not None)):
            continue
        prior = events[i-1]
        if not prior.get("event") or prior.get("clipped"):
            continue
        previous = prior["frame"]-drum_start
        k = int(ticks[i])
        left = (int(ticks[i]-ticks[i-1])-1)//2
        right = (int(ticks[i+1]-ticks[i])-1)//2 if i+1 < len(ticks) else left
        lo, hi = k-min(left, round(.073*rate)), k+min(right, round(.073*rate))
        if (lo-previous >= .080*rate or lo < .074*rate
                or hi+.074*rate > len(drums)):
            continue
        at = _contrast(drums, lo, hi, rate)
        if at is None:
            if event:
                continue
            from .pulse_lead import bass_step
            candidate = bass_step(x, drums, lo, hi, rate)
        elif .014*rate <= at-previous <= .083*rate:
            candidate = _joint(x, drums, at, rate)
            if candidate is None and not event and at-previous < .028*rate:
                candidate = _sharp(x, drums, at, rate)
            if (candidate is None and event and row["reason"] in ("verified_ramp", "local_prediction")
                    and not event.get("tone_fit") and not event.get("noise_fit")
                    and event.get("stereo_correlation", 0.) >= .97):
                from .pulse_lead import bass_envelope
                candidate = bass_envelope(x, drums, at, rate, row["frame"]-drum_start)
        else:
            continue
        if candidate is None:
            continue
        frame, proof = candidate
        if (not lo+.001*rate <= frame <= hi-.001*rate
                or not .016*rate <= frame-previous <= .080*rate):
            continue
        if frame-previous < .026*rate:
            # Observation only. Do not use a short gap for time correction.
            if event:
                continue
            if not _short_gap(x, drums, frame, rate):
                if "layer" not in proof:
                    continue
                upper = _high_rise(x, drums, frame, rate, proof["layer"]["hz"])
                if not upper:
                    continue
                proof["upper_rise"] = upper
            proof["close_pair"] = True
        frame += drum_start
        if (i+1 < len(events) and events[i+1].get("frame") is not None
                and events[i+1]["frame"]-frame < .026*rate):
            continue
        if event:
            if not 0 < abs(frame-row["frame"]) <= .0015*rate:
                continue
            proof.update(prior=event, prior_frame=row["frame"])
        reason = "overlapping_tone" if "layer" in proof else "overlapping_edge"
        observed = dict(method=reason, offset=int(frame-q[i]), **proof)
        out[i] = dict(row, reason=reason, frame=frame, event=observed)
    return out
