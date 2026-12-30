"""Cross-check a short, pitched stereo attack in two measurement domains.

A ramp fitted to a ringing partial can slide along the preceding cycle. The
sharpest high-order difference can instead lie on the *end* of the ramp.
Require agreement of both, across prediction filters and body lengths.
A longer or unclear rise keeps its original marker. Estimates remain for
listening, even when a separate layer corroborates the edge.
"""
from __future__ import annotations

import numpy as np

from .attack_tonal import _peaks, _tone_trial


def _curvature(x, at, rate):
    """Whiten the joint channels outside the attack and find local corners."""
    pre = round(.018*rate)
    if at < pre or len(x) < at+pre:
        return
    raw = x[at-pre:at+pre].astype(float)
    obs = []
    for order in (3, 4, 5):
        d = np.diff(raw, n=order, axis=0)
        origin = pre-(order+1)//2
        before = d[:origin-round(rate*.003)]
        later = d[origin+round(rate*.005):]
        room = round(rate*.001)
        bg = np.concatenate((before, later))
        power, axis = np.linalg.eigh(bg.T@bg/len(bg))
        std = axis/np.sqrt(np.maximum(power, max(power[-1]*.0002, 1.e-12)))
        z = d@std
        en = (z*z).sum(1)
        score = np.convolve(en, [.25, .5, .25], "same")
        ix = np.arange(origin-room, origin+room+1)
        start = ix[np.argmax(score[ix])]
        far = ix[np.abs(ix-start) > .00015*rate]
        ratio = score[start]/max(1.e-10, np.max(score[far]))
        if start in (ix[0], ix[-1]) or score[start] < 3. or ratio <= 1.:
            return
        obs.append(dict(order=order, frame=int(start-origin+at), dominance=float(ratio),
                        score=float(score[start])))
    return obs


def _measure(x, centre, radius, rate, prior):
    peaks = _peaks(x, centre, radius, rate)
    if not peaks:
        return
    peak = peaks[0]
    f, start = peak["centre"], peak["start"]
    if (not 285 < f < 1850 or peak["score"] < 2.1 or peak["share"] < .34
            or (len(peaks) > 1 and peaks[1]["score"]*1.65 > peak["score"])):
        return
    bodies = []
    for alpha in (.995, .97):
        for short in (False, True):
            v = _tone_trial(x, start, f, rate, alpha, second=short)
            if (not v or v["coherence"] < .99 or v["quality"] < .22 or v["fit"] < .2
                    or not .01 < v["decay"] < .2 or abs(v["frequency"]-f) > 45
                    or v["length"]*1000 > rate):
                return
            bodies.append(dict(v, emphasis=alpha, short=short))
    stamps = [v["frame"] for v in bodies]
    freq = [v["frequency"] for v in bodies]
    if ((max(stamps)-min(stamps))*8000 > rate or max(freq)-min(freq) > 14
            or max(v["sharp"] for v in bodies) < 5):
        return
    corners = _curvature(x, min(stamps), rate)
    if not corners:
        return
    trials = sorted(stamps+[v["frame"] for v in corners])
    if ((trials[-1]-trials[0])*8000 > rate or
            any(abs(t-centre) > radius or abs(t-prior)*4000 <= rate for t in trials)):
        return
    t = trials.pop(len(trials)//2)
    return dict(method="curvature", frame=t, peak=peak, views=bodies, corners=corners,
                trials=[t, *trials])


def pitched_corner(x, centre, radius, rate, prior):
    """Refine only previously measured times. No onset is inferred from silence."""
    if prior is None or rate < 22050 or radius <= 0:
        return
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            return _measure(x, centre, radius, rate, prior)
    except (np.linalg.LinAlgError, FloatingPointError):
        return
