"""Separate a fresh attack from the ringing tail of a nearby stroke.

A bright sustained partial can hide a bass rise, or vice versa. Estimate
the earlier partials from pre-attack samples by subspace rotation (ESPRIT).
Project them out of the samples and the Jacobian of the local onset fit.
This is a measurement only. Neither deck is resynthesized or time-shifted.
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt

from .pulse_detail import _fit
from .pulse_foreground import _contrast
from .pulse_masked import _confirm
from .review_percussion import _check_inputs


def _low_region(y, lo, hi, rate):
    pad = round(.025*rate)
    filt = butter(4, 700., fs=rate, output="sos")
    slab = sosfiltfilt(filt, y[lo-pad:hi+2*pad], axis=0)
    k = _contrast(slab, pad, pad+hi-lo, rate)
    if k is not None:
        return k+lo-pad


def _background(x, at, rate):
    # Keep the entire possible leading edge out of the nuisance estimate.
    # Discard unresolved and growing poles. The original, undecimated
    # channels are used for timing, including for opposite polarity.
    times = np.arange(-round(.006*rate), round(.010*rate))
    pre = x[at-round(.021*rate):at-round(.002*rate)].astype(float)
    step = max(1, rate//19000)
    buf = pre[::step]
    frames = max(40, len(buf)//3)
    y0 = np.lib.stride_tricks.sliding_window_view(buf, frames, axis=0).reshape(-1, frames)
    energy, modes = np.linalg.eigh(y0.T@y0)
    floor = max(.00008*energy[-1], 20.*np.median(energy), 1.e-7)
    use = np.flatnonzero(energy > floor)[-16:]
    q = modes[:, use]
    if not len(use):
        return None
    rotation = np.linalg.lstsq(q[:-1], q[1:], rcond=1.e-8)[0]
    roots = np.linalg.eigvals(rotation)
    rows = []
    for p in roots:
        if p.imag < 0 or abs(p) < 1.e-9:
            continue
        loss = -np.log(abs(p))/step
        hz = np.angle(p)*rate/(2*np.pi*step)
        if hz > 9000 or not -.025 < loss*rate/1000 < .25:
            continue
        phase = times*(np.angle(p)/step)
        amp = np.exp(-loss*times)
        rows.append(amp*np.cos(phase))
        if p.imag > 0:
            rows.append(amp*np.sin(phase))
    if not rows:
        return None
    basis = np.linalg.qr(np.column_stack(rows), mode="reduced")[0]
    sig = x[times+at].astype(float)
    return times*1000./rate, sig-basis@(basis.T@sig), basis


def _seed(samples, t, basis, freq):
    """Choose a coarse envelope for a continuous, unquantized fit."""
    phase = t*freq
    unit = np.column_stack([np.sin(phase), np.cos(phase)])
    trials = []
    for rise in (.08, .55, 1.3, 2.4, 4.):
        for centre in (-.6, .0, .45):
            begin = centre-.26*rise
            env = np.clip((t-begin)/rise, 0., 1.)*np.exp(-.06*t)
            q = unit*env[:, None]
            q -= basis@(basis.T@q)
            try:
                w = np.linalg.solve(q.T@q, q.T@samples)
            except np.linalg.LinAlgError:
                continue
            loss = np.mean((q@w-samples)**2)
            trials.append((loss, [*w, freq, 0., .06, begin, rise]))
    if trials:
        cost, init = min(trials, key=lambda p:p[0])
        if cost <= .36 and max(abs(np.asarray(init[:2]))) <= 9:
            return init


def _partial(x, at, rate):
    patch = _background(x, at, rate)
    if patch is None:
        return None
    t, z, basis = patch
    v, axes = np.linalg.eigh(z.T@z)
    if v[-1] < len(t)*.00001 or v[0] > .03*v[-1]:
        return None
    s = z@axes[:, -1]
    s /= np.sqrt(np.mean(s*s))
    idx = int(np.argmax(abs(np.fft.rfft(s, n=rate//10))[4:]))+4
    if idx > min(.044*rate, 1250):
        return None
    # The short view often puts unresolved bass components in one FFT
    # lobe. Start the optimizer in the bass band, never infer a beat time.
    freq = 2*np.pi*(idx*.01 if idx > 20 else .075)
    init = _seed(s, t, basis, freq)
    if init is None:
        return None
    low = [-12., -12., max(.14, freq-.6), -.05, -.03, -2.5, .04]
    high = [12., 12., freq+.6, .05, .40, 1.8, 5.]
    est = _fit(s, t, init, background=basis, bounds=(low, high))
    if not est.success or not np.all(np.isfinite(est.x)):
        return None
    _, _, f, drift, decay, onset, rise = est.x
    noise = np.sqrt(np.mean(est.fun**2))
    if (noise > .05 or not .1 < rise < 4.8 or not .014 < decay < .30
            or abs(onset) > 1.6 or f+18*drift < .18):
        return None
    variance = np.linalg.inv(est.jac.T@est.jac)[5, 5]
    if not variance > 0:
        return None
    se = np.sqrt(variance)*noise
    if not se < .025:
        return None
    return dict(first=float(onset*rate/1000+1), hz=float(f*1000/(2*np.pi)),
                drift=float(drift), decay=float(decay), rise_ms=float(rise),
                error=float(noise), sensitivity_us=float(se*1000), rank=basis.shape[1])


def _measure(x, y, at, rate):
    try:
        layer = _partial(y, at, rate)
        if layer is None:
            return None
        raw = _partial(x, at, rate)
    except np.linalg.LinAlgError:
        return None
    if (raw is None or abs(raw["first"]-layer["first"])*1.e6 > 50*rate or
            any(abs(raw[k]-layer[k]) > cap for k, cap in
                (("hz", 3.), ("rise_ms", .075), ("decay", .007), ("drift", .003)))):
        return None
    return int(at+round(.5*(raw["first"]+layer["first"]))), dict(source=raw, layer=layer)


def recover_underlay(source, drums, events, rate, *, drum_start=0):
    """Measure a second, distinct strike. Keep short gaps out of playback control."""
    from .pulse_overlap import _short_gap

    ticks = _check_inputs(source, [u["guide"] for u in events], rate, fast=True)
    if (not isinstance(drum_start, (int, np.integer)) or drum_start < 0 or
            drum_start+len(drums) > len(source)):
        raise ValueError("Invalid origin for underlay analysis")
    guides = _check_inputs(drums, ticks-drum_start, rate, fast=True)
    x = source[drum_start:drum_start+len(drums)]
    result = list(events)
    radius, margin = round(.073*rate), round(.068*rate)
    for i, row in enumerate(events):
        event = row.get("event")
        if (row["slot"] != i or (event and
                row.get("frame") != int(ticks[i])+event["offset"])):
            raise ValueError("Invalid underlay observation")
        if (i == 0 or row.get("manual") or row.get("locked") or row.get("clipped")
                or (event and (row["reason"] != "local_prediction" or
                               event.get("method") != row["reason"] or event.get("tone_fit")))
                or (not event and row.get("frame") is not None)):
            continue
        prev = events[i-1]
        if not prev.get("event") or prev.get("clipped") or prev.get("frame") is None:
            continue
        previous = prev["frame"]-drum_start
        centre = int(guides[i])
        left = (centre-int(guides[i-1])-1)//2
        right = (int(guides[i+1])-centre-1)//2 if i+1 < len(guides) else left
        lo, hi = centre-min(left, radius), centre+min(right, radius)
        if lo-previous > .080*rate or lo < margin or hi+margin > len(drums):
            continue
        cue = _contrast(drums, lo, hi, rate)
        if cue is None:
            cue = _low_region(drums, lo, hi, rate)
        if cue is None or not .020*rate < cue-previous < .081*rate:
            continue
        if event and abs(row["frame"]-drum_start-cue) > .0015*rate:
            continue
        measurement = _measure(x, drums, cue, rate)
        if measurement is None:
            continue
        at, proof = measurement
        gap = at-previous
        if not lo+.001*rate <= at <= hi-.001*rate or not .021*rate <= gap <= .080*rate:
            continue
        if gap < .026*rate:
            if event or not _short_gap(x, drums, at, rate):
                continue
            proof["close_pair"] = True
        stamp = at+drum_start
        if i+1 < len(events) and events[i+1].get("frame") is not None:
            if events[i+1]["frame"]-stamp < .026*rate:
                continue
        if event:
            if not .00025*rate < abs(stamp-row["frame"]) <= .001*rate:
                continue
            if any(not s[at-round(.002*rate):at].any() for s in (x, drums)):
                continue
            proof.update(prior=event, prior_frame=row["frame"])
        support = _confirm(x, drums, at, rate)
        if len(support) < 2:
            continue
        proof.update(support=support, method="separate_partial", offset=stamp-int(ticks[i]))
        result[i] = dict(row, frame=stamp, reason=proof["method"], event=proof)
    return result
