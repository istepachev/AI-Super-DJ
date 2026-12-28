"""Fit a swept, slowly rising low attack in two audio observations.

The attack is the start of the envelope. The first peak of a bass
oscillation, a beat guide and a fit to a single source are insufficient.
No model waveform is written to audio.
"""
from copy import deepcopy

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import butter, sosfiltfilt


def _residual(x, at, rate, project):
    # All inputs of the predictor, even at the last sample of the
    # observation interval, must precede the candidate by at least 8 ms.
    start = at-round(.037*rate)
    split = at-round(.007*rate)
    ticks = np.arange(start, at+round(.032*rate))
    samples = x[ticks].astype(float)
    lag = round(.041*rate)
    pred = ticks[:, None]-lag-np.rint(np.linspace(0,.009*rate,36)).astype(int)
    for j in range(2):
        past = x[pred, j].astype(float)
        train = slice(0, split-start, max(1, rate//24000))
        base = past[train]
        gram = base.T@base
        gram.flat[::len(gram)+1] += max(1.e-8, gram.trace()*2.e-6)
        fit = np.linalg.solve(gram, base.T@samples[train, j])
        samples[:, j] -= past@fit
    keep = ticks >= at-round(.006*rate)
    if not project:
        return (ticks[keep]-at)*(1000./rate), samples[keep], np.empty((keep.sum(),0))
    # During the held-out part of a long note a small change of the
    # accompaniment can otherwise bias the fitted rise. Use only the
    # dominant periodic components of the *earlier* samples. Profile their
    # amplitudes out of both the residual and the model's Jacobian.
    design = x[pred[keep,::2]].astype(float).reshape(int(keep.sum()), -1)
    energy, modes = np.linalg.eigh(design.T@design)
    limit = max(.015*energy[-1], 60*np.median(energy), 1.e-7)
    selected = np.flatnonzero(energy > limit)[-8:]
    basis = (design@modes[:,selected])/np.sqrt(energy[selected])
    return (ticks[keep]-at)*(1000./rate), samples[keep], basis


def _initial(t, x, rate):
    # Sign alternations rather than tempo give an initial pitch trace.
    signal = sosfiltfilt(butter(2, 340, fs=rate, output="sos"), x)
    c = np.flatnonzero(np.diff(np.signbit(signal)))
    c = c[(t[c]>1.) & (t[c]<30.)]
    if len(c) < 4 or len(c)>20:
        return None
    zero = t[c]-signal[c]/(signal[c+1]-signal[c])*1000/rate
    if np.diff(zero).min()<1.2:
        return None
    inverse = .03
    def deform(time):
        return time+np.expm1(-inverse*time)/inverse
    design = np.stack((zero, -deform(zero), np.ones(len(zero))), axis=1)
    omega, depth, _ = np.linalg.lstsq(design, np.arange(len(zero))*np.pi, rcond=None)[0]
    if not (.30 < omega < 2.5 and .05 < depth < 2.4):
        return None
    phase = omega*t-depth*deform(t)
    basis = np.stack((np.sin(phase), np.cos(phase)), axis=1)
    fits = []
    for width in (1., 4., 8., 14., 21.):
        u = basis*np.clip((t+.25)/width, 0., 1.)[:, None]
        a, b = np.linalg.lstsq(u, x, rcond=None)[0]
        fits.append((np.mean((u@[a,b]-x)**2), [a,b,omega,depth*inverse,inverse,0.,-.25,width]))
    error, start = min(fits, key=lambda v:v[0])
    return start if error <= .25 and max(abs(start[0]),abs(start[1]))<9 else None


def _solve(t, samples, start, basis):
    def project(z):
        return z-basis@(basis.T@z) if basis.shape[1] else z

    observed = project(samples)
    def model(p, jac=False):
        a, b, omega, curvature, inv, decay, onset, length = p
        depth = curvature/inv
        em = np.expm1(-t*inv)
        phi = t+em/inv
        phase = omega*t-depth*phi
        s, c = np.sin(phase), np.cos(phase)
        carrier = a*s+b*c
        ramp = (t-onset)/length
        atten = np.exp(-t*decay)
        env = atten*np.clip(ramp, 0., 1.)
        y = env*carrier
        if not jac:
            return project(y)-observed
        delta = env*(a*c-b*s)
        speed = depth*(t*(1+em)+em/inv+phi)/inv
        rising = -np.where((ramp>0.) & (ramp<1.), carrier*atten/length, 0.)
        return project(np.stack((env*s, env*c, delta*t, -delta*phi/inv, delta*speed,
                         -y*t, rising, rising*ramp), axis=1))
    return least_squares(model, start, jac=lambda p:model(p,True),
                         bounds=([-10,-10,.3,.0001,.004,-.012,-3.,.4],
                                 [10,10,2.5,.38,.17,.12,1.9,24.]),
                         max_nfev=42, x_scale='jac', ftol=1.e-7, gtol=1.e-7, xtol=1.e-7)


def _fit(x, at, rate, *, project=False):
    t, residual, basis = _residual(x,at,rate,project)
    noise = np.maximum(1.e-6, np.sqrt(np.mean(residual[t < -3]**2, axis=0)))
    v = residual/noise
    body = v[(t>=1.) & (t<=28.)]
    power, axes = np.linalg.eigh(body.T@body)
    if power[1] < 100*len(body) or power[0] > .02*power[1]:
        return None
    samples = v@axes[:,1]/np.sqrt(power[1]/len(body))
    sigma = max(1.e-6, np.sqrt(np.mean(samples[t < -3]**2)))
    if sigma > .06:
        return None
    seed = _initial(t, samples, rate)
    if seed is None:
        return None
    fit = _solve(t, samples, seed, basis)
    if not fit.success or not np.all(np.isfinite(fit.x)):
        return None
    a,b,omega,curvature,inv,decay,onset,rise = fit.x
    depth = curvature/inv
    error = np.sqrt(np.mean(fit.fun**2))
    leading = np.sqrt(np.mean(fit.fun[(t>=onset-1) & (t<=onset+rise)]**2))
    try:
        se2 = np.linalg.inv(fit.jac.T@fit.jac)[6,6]
    except np.linalg.LinAlgError:
        return None
    if not se2 > 0:
        return None
    se = np.sqrt(se2)*max(sigma, error)
    hz = 1000./(2*np.pi)
    first = hz*(omega+depth*np.expm1(-onset*inv))
    last = hz*(omega+depth*np.expm1(-30*inv))
    if (se > .034 or error > 2.*sigma or leading > 2.*sigma
            or abs(onset) >= 2.6 or not .5 < rise < 22. or decay < -.002
            or not 55 < first < 290 or not 30 < last < first*.89):
        return None
    return dict(first=float(onset*rate/1000+1), rise_ms=float(rise),
                start_hz=float(first), end_hz=float(last),
                error_ratio=float(error/sigma), leading_ratio=float(leading/sigma),
                sensitivity_us=float(se*1000))


def _agreement(x, y, candidate, rate):
    """Fit independent onsets before comparing the two recordings."""
    at = candidate["region"]
    if not candidate["corroborated"] and not candidate["joint_phase"]:
        return None
    first = _fit(y, at, rate)
    if not first:
        return None
    other = _fit(x, at, rate)
    if not other:
        return None
    def consistent(left, right):
        return (abs(left["first"]-right["first"])*1.e6 <= 75*rate and
                abs(left["rise_ms"]-right["rise_ms"]) <= .15 and
                all(abs(left[k]-right[k]) <= 1.5 for k in ("start_hz", "end_hz")))

    evidence = {}
    if not consistent(first, other):
        if abs(first["first"]-other["first"])*1.e6 > 125*rate:
            return None
        # A slowly changing musical background can bias a rise fit.
        # Removing periodic components is useful only when the two
        # original onset times already agree to half the full tolerance.
        left = _fit(y, at, rate, project=True)
        right = _fit(x, at, rate, project=True)
        if not (left and right and consistent(left, right)):
            return None
        estimates = [p["first"] for p in (left, right, first, other)]
        if (max(estimates)-min(estimates))*1.e6 > 125*rate:
            return None
        evidence.update(initial_source=other, initial_layer=first)
        first, other = left, right
    fits = [first, other]
    weights = [1/max(2., f["sensitivity_us"])**2 for f in fits]
    delta = round(float(np.average([f["first"] for f in fits], weights=weights)))
    return at+delta, dict(source=other, layer=first, body=candidate, **evidence)


def _same_sweep(x, y, region, seen, frame, trace, rate):
    """Separate a rough envelope estimate from a different stroke.

    For an ambiguous offset require independent re-fitting in a second
    window, starting from the predicted attack instead of the envelope.
    A peak more than half a cycle into the rise also needs a second
    background model and an independently supported phase.
    """
    if abs(seen-region) <= .003*rate and abs(frame-seen) <= .002*rate:
        return True
    highest = max(trace[k]["start_hz"] for k in ("source", "layer"))
    if abs(frame-seen) >= rate*.004:
        return False
    beyond_half = abs(frame-seen)*highest >= .5*rate
    if beyond_half:
        # A late threshold crossing may be on the next lobe. It must
        # still lie in the initial fifth of the same gradual attack.
        rise = min(trace[k]["rise_ms"] for k in ("source", "layer"))
        if not (trace["body"]["joint_phase"] and 0 < seen-frame < .0002*rate*rise):
            return False
    shift = round(.0006*rate)
    second = frame if abs(region-frame) >= shift else frame+(shift if frame >= region else -shift)
    other = [_fit(z, second, rate) for z in (x, y)]
    if not all(other):
        return False
    a, b = other
    stamps = [frame, a["first"]+second, b["first"]+second]
    if ((max(stamps)-min(stamps))*1.e6 > 75*rate or
            abs(a["rise_ms"]-b["rise_ms"]) > .15 or
            any(abs(a[key]-b[key]) > 1.5 for key in ("start_hz", "end_hz"))):
        return False
    if beyond_half:
        projected = [_fit(z, second, rate, project=True) for z in (x, y)]
        if not all(projected):
            return False
        stamps.extend(item["first"]+second for item in projected)
        if (max(stamps)-min(stamps))*1.e6 > 40*rate:
            return False
        trace["projected_window"] = dict(shift=second-region,
                                         source=projected[0], layer=projected[1])
    trace["second_window"] = dict(shift=second-region, source=a, layer=b)
    return True


def refine_sweeps(source, drums, events, rate, *, drum_start=0):
    """Refine a sweep or verify a missing hit without quantizing the tempo."""
    from .pulse_chirp import inspect_bodies

    mask = []
    for i, p in enumerate(events):
        if p["slot"] != i or (p.get("event") and
                              p.get("frame") != p["event"]["offset"]+p["guide"]):
            raise ValueError("Sweep measurement does not match its clock")
        mask.append(not (p.get("clipped") or p.get("manual") or p.get("locked")) and
                    (p.get("frame") is None or
                     (p['reason'] in ("sweep", "outer_sweep")
                      and p.get("event") and not p["event"].get("chirp_fit"))))
    ticks = np.asarray([p["guide"] for p in events])
    findings = inspect_bodies(source, drums, ticks, rate, drum_start=drum_start,
                              mask=np.asarray(mask,dtype=bool))
    x = source[drum_start:drum_start+len(drums)]
    result = list(events)
    for detail in findings:
        i = detail["slot"]
        old = events[i]
        seen = old.get("frame")
        if seen is not None:
            if (abs(seen-detail["region"]) > .007*rate or
                    any(not wave[max(0, seen-drum_start-round(.002*rate)):seen-drum_start].any()
                        for wave in (x, drums))):
                continue
        local = dict(detail, region=detail["region"]-drum_start)
        proof = _agreement(x, drums, local, rate)
        if proof is None:
            if seen is None and detail["corroborated"]:
                # A falling bass oscillation is audible in both signals.
                # Keep it separate from confirmed onset frames and votes.
                result[i] = dict(old, bass_body=detail)
            continue
        pos, trace = proof
        frame = int(pos+drum_start)
        if seen is not None and (frame == seen or not _same_sweep(
                x, drums, local["region"], seen-drum_start, pos, trace, rate)):
            continue
        stride = min(np.diff(ticks[max(0,i-1):i+2]))
        if 2*abs(frame-int(ticks[i])) >= stride:
            continue
        if any((frame-result[j]["frame"])*(i-j) < .026*rate for j in (i-1,i+1)
               if 0 <= j < len(events) and result[j].get("frame") is not None):
            continue
        trace["body"] = detail
        trace["previous_frame"] = seen
        e = deepcopy(old.get("event")) or dict(method="verified_sweep")
        e.update(offset=frame-int(ticks[i]), chirp_fit=trace)
        result[i] = dict(old, event=e, frame=frame, reason=e["method"])
    return result
