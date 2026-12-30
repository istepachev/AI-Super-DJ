"""Measure the start of a bass glide against a stable stereo background.

A strong centre tone can hide a quieter instrument panned to the side.
Project out the dominant direction of the *preceding* sound. Check that
several different background widths, then body lengths, independently
reproduce the attack. This reports local timing, not an instrument label.
"""
from __future__ import annotations

import numpy as np
from scipy import fft
from scipy.optimize import least_squares


# (preceding audio in ms, length of the fitted body in ms)
SPANS = ((24, 18), (36, 24), (46, 30), (54, 34))


def _fit_glide(signal, t, hz):
    """Fit phase curvature, amplitude, decay and a freely timed linear rise."""
    y = signal/np.sqrt(np.mean(signal**2))
    middle = np.exp(-t*.045)
    omega = hz*.002*np.pi
    best = None
    for rise in (.15, 1.3, 2.7, 4.2):
        shape = np.clip(t/rise, 0., 1.)*middle
        basis = shape[:, None]*np.column_stack((np.sin(t*omega), np.cos(t*omega)))
        coeff = np.linalg.lstsq(basis, y, rcond=None)[0]
        loss = np.mean((y-basis@coeff)**2)
        if best is None or loss < best[0]:
            best = loss, (*coeff, omega, 0., .045, 0., rise)

    def model(params, jac=False):
        a, b, w, q, d, r, u = params
        phase = w*t+q*t*t
        s, c = np.sin(phase), np.cos(phase)
        gain = np.exp(-d*t)
        age = (t-r)/u
        env = gain*np.clip(age, 0., 1.)
        wave = a*s+b*c
        val = wave*env
        if not jac:
            return val-y
        angle = env*(a*c-b*s)
        front = -np.where((age > 0.) & (age < 1.), gain*wave/u, 0.)
        return np.column_stack((env*s, env*c, angle*t, angle*t*t, -val*t, front, age*front))

    if np.max(abs(np.asarray(best[1][:2]))) >= 10:
        return
    solution = least_squares(
        model, best[1], jac=lambda p: model(p, True),
        bounds=([-10., -10., .15, -.035, .005, -4., .03],
                [10., 10., 1.95, .035, .23, 4., 5.]), max_nfev=32)
    if not solution.success or np.any(solution.active_mask):
        return
    a, b, w, q, d, onset, rise = solution.x
    noise = np.sqrt(np.mean(solution.fun**2))
    info = solution.jac.T@solution.jac
    if np.linalg.cond(info) > 1.e13:
        return
    # Reject poorly constrained starts. This is a local sensitivity
    # diagnostic, not a population confidence interval.
    jitter = noise*np.sqrt(np.linalg.inv(info)[5, 5])
    return dict(frequency=float(w/(np.pi*.002)), slope=float(q*1.e6/np.pi),
                decay=float(d), time=float(onset), length=float(rise),
                noise=float(noise), jitter=float(jitter))


def _project(x, centre, rate, pre, post):
    width = round(pre*rate/1000)
    if centre < width or centre+round(post*rate/1000) > len(x):
        return
    prior = x[centre-width:centre-round(rate*.004)].astype(float)
    v, q = np.linalg.eigh(prior.T@prior/len(prior))
    if v[0] <= 1.e-11 or v[1] < v[0]*35:
        return
    beam = q[:, 0]
    t = np.arange(-round(.006*rate), round(.001*post*rate))
    z = x[t+centre]@beam
    a = z[t >= 0]
    change = np.mean(a**2)/v[0]
    if change < 250:
        return
    bins = round(rate*.15)
    f = abs(fft.rfft(a*np.hanning(len(a)), n=bins, workers=1))**2
    i = int(f.argmax())
    hz = i*rate/bins
    share = f[max(0, i-15):i+16].sum()/max(f.sum(), 1.e-14)
    if not 42 <= hz <= 235 or share < .96:
        return
    fit = _fit_glide(z, 1000*t/rate, hz)
    if fit is None:
        return
    # The fitted intersection is the last sample with zero ramp gain.
    frame = centre+round(fit["time"]*.001*rate)+1
    return dict(frame=frame, pre=pre, post=post, direction_ratio=float(v[1]/v[0]),
                change=float(change), axis=beam.tolist(), share=float(share), **fit)


def _consistent(views):
    return (tuple((v["pre"], v["post"]) for v in views) == SPANS
            and all(v["direction_ratio"] >= 35 and v["change"] >= 250 and v["share"] >= .96
                    and v["noise"] <= .065 and v["jitter"] <= .025
                    and .1 < v["length"] < 4.2 and .01 < v["decay"] < .2
                    and 40. <= v["frequency"] <= 240.
                    and 32. <= v["frequency"]+.001*v["post"]*v["slope"] <= 285.
                    and 180. <= abs(v["slope"]) <= 9000.
                    and abs(np.dot(v["axis"], views[0]["axis"])) > .999 for v in views)
            and all(np.ptp([v[k] for v in views]) <= span
                    for k, span in (("frequency", 4.), ("slope", 240.), ("length", .2))))


def valid_glide(proof):
    views = proof["views"]
    frames = sorted(v["frame"] for v in views)
    return (proof["method"] == "glide" and _consistent(views)
            and frames == sorted(proof["trials"]) and frames[1] == proof["frame"]
            and proof["trials"][0] == frames[1])


def glide(x, centre, rate, prior):
    """Return no change if the stereo direction is weak or unstable."""
    if prior is None or not 22050 <= rate <= 192000:
        return
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            views = []
            for pre, post in SPANS:
                v = _project(x, int(centre), int(rate), pre, post)
                if (not v or v["noise"] > .065 or v["jitter"] > .025
                        or abs(v["frame"]-prior)*4000 <= rate
                        or abs(v["frame"]-prior) > .0035*rate):
                    return
                views.append(v)
            stamps = sorted(v["frame"] for v in views)
            if not _consistent(views) or (stamps[-1]-stamps[0])*8000 > rate:
                return
            frame = stamps.pop(1)
            return dict(method="glide", frame=frame, views=views, trials=[frame, *stamps])
    except (np.linalg.LinAlgError, FloatingPointError):
        return
