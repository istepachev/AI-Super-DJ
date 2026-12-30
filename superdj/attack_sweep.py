"""Identify a falling-pitch bass transient competing with a band maximum.

Scan the complete subdivision. A sharp turn by itself is insufficient.
The same stereo direction must exhibit an audible bass attack, a downward
sweep and a decay, on three time scales. Multiple plausible drums remain
unresolved. Proposals are for listening, not for modifying the beat map.
"""
from __future__ import annotations

import numpy as np
from scipy import fft
from scipy.signal import find_peaks

from .attack_ramp import _kernel


# The support of an n-th difference grows as sqrt(n) samples. Limit
# smearing in milliseconds at lower sampling rates.
def orders(rate):
    # Above 96 kHz a given physical slope is distributed over more samples.
    # Avoid excessively narrow high-pass filters in this band.
    scale = min(1., (rate/48000)**2, 96000/rate)
    return tuple(2*round(v*scale) for v in (27, 24, 31))


BODIES = (12, 18, 24)


def _whiten(x):
    v, a = np.linalg.eigh(x.T@x/len(x))
    return a/np.sqrt(np.maximum(v, max(1.e-14, v[-1]*3.e-5)))


def _check_region(z, p, rate):
    """Distinguish a unique step from two opposing ends of a rise."""
    width, radius = round(.018*rate), round(.0045*rate)
    bg = np.vstack((z[p-width:p-radius], z[p+radius:p+width]))
    ray = _whiten(bg)
    level = np.linalg.norm(z[p-radius:p+radius]@ray, axis=1)
    local = find_peaks(level, distance=max(1, round(.00016*rate)))[0]
    if len(local) < 3:
        return
    top = local[np.argsort(-level[local])[:3]]
    first, second, third = level[top]
    base = max(1.e-9, np.percentile(np.linalg.norm(bg@ray, axis=1), 99.9))
    if first < 24 or first < 4*base or first < 5*third:
        return
    a, b = top[:2]+p-radius
    cosine = None
    if second > first*.12:
        if second < 14 or second < 2.8*base or second < 3*third:
            return
        if not rate*.00022 <= abs(a-b) <= .0035*rate:
            return
        cosine = float((z[a]@z[b])/max(1.e-24, np.linalg.norm(z[a])*np.linalg.norm(z[b])))
        if cosine > -.97:
            return
        start, end = sorted((a, b))
    else:
        if first < 15*base or first < 20*second:
            return
        start = end = a
    return dict(start=int(start), length=int(end-start), peak=float(first),
                other=float(second), third=float(third), background=float(base),
                cosine=cosine, axis=(z[start]/np.linalg.norm(z[start])).tolist())


def _edges(signal, centre, radius, rate, order):
    width = radius+round(.028*rate)
    if centre-width < 0 or centre+width > len(signal):
        return []
    raw = signal[centre-width:centre+width].astype(float)
    y = np.diff(raw, n=order, axis=0)
    z = np.column_stack([np.correlate(col, _kernel(order), "valid") for col in y.T])
    origin = width-order+1
    # Limit the contribution of the strongest edge to the search covariance.
    joint = np.linalg.norm(z, axis=1)
    cap = max(1.e-8, np.percentile(joint, 85))
    clipped = z/np.maximum(1., joint[:, None]/cap)
    power = np.linalg.norm(z@_whiten(clipped), axis=1)
    peaks = find_peaks(power, distance=max(1, round(.00016*rate)))[0]
    peaks = peaks[np.abs(peaks-origin) < radius+round(.004*rate)]
    peaks = peaks[power[peaks] >= 7.]
    if not len(peaks):
        return []
    groups = []
    for p in peaks[np.argsort(-power[peaks])[:12]]:
        if not any(abs(q-p) < round(.005*rate) for q in groups):
            groups.append(p)
    found = []
    for p in groups[:6]:
        proof = _check_region(z, p, rate)
        if proof:
            at = proof.pop("start")-origin+centre+1
            if abs(at-centre) < radius and at+proof["length"] < centre+radius:
                found.append(dict(proof, order=order, frame=at))
    return found


def _pitch_observations(signal, t, rate, axis):
    """Keep the same three observation intervals across bass estimators."""
    scores = []
    for ms in BODIES:
        b = round(ms*rate/1000)
        if t < 2*b or t+2*b > len(signal):
            return
        raw = signal[t-2*b:t+2*b].astype(float).reshape(4, b, 2)
        f = fft.rfft(raw*np.hanning(b)[None, :, None], n=round(rate*.10), axis=1, workers=1)
        tone = np.abs(f@axis)**2
        i = int(np.argmax(tone[2]))
        if not 4 <= i <= 23:
            return
        band = slice(max(0, i-8), i+9)
        amp = tone[:, band].sum(1)
        fresh = f[2, band]
        eig, v = np.linalg.eigh((fresh.T.conj()@fresh).real)
        direction = abs(float(axis@v[:, -1]))
        share = float(amp[2]/max(1.e-12, tone[2].sum()))
        growth, tail, lead = (float(amp[2]/max(1.e-12, amp[k])) for k in (1, 3, 0))
        purity = float(eig[-1]/max(1.e-12, eig.sum()))
        scores.append(dict(ms=ms, hz=i*10, share=share, growth=growth, tail=tail,
                           lead=lead, purity=purity, direction=direction))
    return scores


def _pitch(signal, t, rate, axis):
    """Check rise, channel direction, spectral concentration and decay."""
    scores = _pitch_observations(signal, t, rate, axis)
    if not scores or scores[0]["hz"]-scores[-1]["hz"] < 15:
        return
    if all(min(v["growth"], v["tail"], v["lead"]) >= 1.9 and v["share"] >= .75
           and v["purity"] >= .9 and v["direction"] >= .97 for v in scores):
        return scores


def _sweep(x, centre, radius, rate, old):
    filters = orders(rate)
    views = {}
    choices = []
    for edge in _edges(x, centre, radius, rate, filters[0]):
        at = edge["frame"]
        body = _pitch(x, at, rate, np.asarray(edge["axis"]))
        if not body:
            continue
        tests = [edge]
        for order in filters[1:]:
            if order not in views:
                views[order] = _edges(x, centre, radius, rate, order)
            eligible = [v for v in views[order] if abs(v["frame"]-at) <= .00008*rate
                        and abs(v["length"]-edge["length"]) <= .00008*rate
                        and abs(np.dot(v["axis"], edge["axis"])) >= .97]
            if len(eligible) != 1:
                break
            tests.extend(eligible)
        if len(tests) == len(filters):
            choices.append((tests, body))
    if len(choices) != 1:
        return
    tests, body = choices[0]
    stamps = sorted(v["frame"] for v in tests)
    ends = [v["frame"]+v["length"] for v in tests]
    if (max(stamps[-1]-stamps[0], max(ends)-min(ends))*8000 > rate
            or min(abs(t-old) for t in stamps)*4000 <= rate):
        return
    # A short filter can resolve an earlier corner blurred by all longer
    # filters. Do not select the louder end of a narrow rise in that case.
    witness = min(16, min(filters)-2)
    nearby = _edges(x, centre, radius, rate, witness)
    for v in nearby:
        if (min(abs(v["frame"]-stamps[1]), abs(v["frame"]+v["length"]-stamps[1]))
                <= .0035*rate and abs(v["frame"]-stamps[1])*8000 > rate):
            return
    frame = stamps.pop(1)
    return dict(method="bass_sweep", frame=frame, rate=rate, views=tests, body=body,
                witness_order=witness, witness=nearby,
                trials=[frame, *stamps])


def bass_sweep(x, centre, radius, rate, prior):
    """Never infer an onset from a clock, or override any prior here."""
    if prior is None or radius <= 0 or not 22050 <= rate <= 192000:
        return
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            return _sweep(x, int(centre), int(radius), int(rate), int(prior))
    except (np.linalg.LinAlgError, FloatingPointError):
        return

def valid_sweep(run):
    """Check stored evidence before counting a crop in the comparison."""
    rate = run["rate"]
    if type(rate) is not int or not 22050 <= rate <= 192000:
        return False
    views, body = run["views"], run["body"]
    frames = sorted(v["frame"] for v in views)
    ends = [v["frame"]+v["length"] for v in views]
    if (run["method"] != "bass_sweep" or run["witness_order"] != min(16, min(orders(rate))-2)
            or tuple(v["order"] for v in views) != orders(rate)
            or tuple(v["ms"] for v in body) != BODIES
            or sorted(run["trials"]) != frames or run["trials"][0] != run["frame"]
            or run["frame"] != frames[1] or body[0]["hz"]-body[-1]["hz"] < 15
            or max(frames[-1]-frames[0], max(ends)-min(ends))*8000 > rate):
        return False
    for v in run["witness"]:
        dt = v["frame"]-run["frame"]
        if (v["order"] != run["witness_order"] or
                (min(abs(dt), abs(dt+v["length"])) <= .0035*rate and abs(dt)*8000 > rate)):
            return False
    for v in views:
        first, second, base = v["peak"], v["other"], v["background"]
        if not (first >= max(24, 4*base, 5*v["third"]) and base > 0
                and abs(np.dot(v["axis"], views[0]["axis"])) >= .97):
            return False
        if second > first*.12:
            if not (second >= max(14, 2.8*base, 3*v["third"])
                    and v["cosine"] <= -.97 and .00022*rate <= v["length"] <= .0035*rate):
                return False
        elif not (first >= max(15*base, 20*second) and v["length"] == 0):
            return False
    return all(40 <= v["hz"] <= 230 and min(v["growth"], v["tail"], v["lead"]) >= 1.9
               and v["share"] >= .75 and v["purity"] >= .9 and v["direction"] >= .97
               for v in body)
