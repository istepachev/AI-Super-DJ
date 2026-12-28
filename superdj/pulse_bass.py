"""Additional synchronization evidence for bass-dominated transients.

An isolated estimate only proposes a time. Verify the actual stereo mix
at that time. The lag search, duration tests and runner-up margins come
from the same detector as the first pass. All processing is analysis only.
"""
import numpy as np
from scipy.signal import butter, correlate, find_peaks, sosfilt


def _joint_prediction(x, y, h, rate, span, stride, delay):
    """Fit a causal stereo predictor to the mixture *before* the stroke.

    Apply the same transform to both signals. The two outputs retain their
    original common clock, without signal-specific filtering delays.
    """
    width = min(48, round(rate*(.0005 if stride <= 2 else .002/3)))
    start = h-round(span*rate)
    offsets = delay+np.arange(width)*stride
    ticks = np.arange(start, h-round(.0018*rate))
    past = x[ticks[:, None]-offsets].reshape(len(ticks), -1)
    gram = past.T@past
    gram.flat[::len(gram)+1] += max(gram.trace()*.00003, 1.e-10)
    weights = np.linalg.solve(gram, past.T@x[ticks])
    ticks = np.arange(start, h+round(.024*rate))

    def apply(signal):
        v = signal.copy()
        past = signal[ticks[:, None]-offsets].reshape(len(ticks), -1)
        v[ticks] -= past@weights
        return v

    return apply(x), apply(y)


def _bass_views(x, y, h, rate):
    from .pulse_masked import _background, _spatial

    for span, stride, delay, cutoff in ((.016, 1, 1, 1650), (.032, 2, 3, 850),
                                        (.016, 5, 1, 1250)):
        u, v = _joint_prediction(x, y, h, rate, span, stride, delay)
        filt = butter(2, cutoff, fs=rate, output="sos")
        s, t = (sosfilt(filt, wave, axis=0) for wave in (u, v))
        axis = _spatial(s, t, h, rate)
        yield f"vector_{cutoff}", (s@axis)[:, None], (t@axis)[:, None]
    u = _background(x, h, rate, .030)
    axis = _spatial(u, y, h, rate)
    yield "pitched_bed", (u@axis)[:, None], (y@axis)[:, None]


def _similar_beds(x, frame, rate):
    """Locate two repetitions by audio preceding the putative new stroke.

    Search at lower resolution, then refine on the original stereo samples.
    The final 3 ms and the entire attack are held out of this selection.
    """
    stride = max(1, round(rate/12000))
    lo = -round(.015*rate)
    hi = -round(.003*rate)
    size = (hi-lo)//stride
    left = max(0, frame-round(7.2*rate))
    right = min(len(x), frame+round(7.2*rate))
    n = (right-left)//stride
    if n < 3*size:
        return
    def coarse(signal):
        return signal.reshape(-1, stride, 2).mean(axis=1, dtype=np.float64)
    ref = coarse(x[frame+lo:frame+lo+size*stride])
    data = coarse(x[left:left+n*stride])
    energy = np.r_[0., np.cumsum((data**2).sum(axis=1))]
    norm = np.maximum(0., energy[size:]-energy[:-size])
    score = correlate(data, ref, mode="valid", method="fft")[:, 0]
    score /= np.sqrt(norm*np.sum(ref**2)+1.e-15)
    peaks = find_peaks(score, height=.87, distance=round(.16*rate/stride))[0]
    hits = []
    for k in peaks[np.argsort(-score[peaks], kind="stable")[:5]]:
        tick = int(left+stride*k-lo)
        if (abs(tick-frame) < .16*rate or tick < .070*rate or
                tick+.070*rate > len(x)):
            continue
        ref = x[frame+lo:frame+hi].astype(float)
        best = (-1., 0)
        for pt in range(tick-stride, tick+stride+1):
            window = x[pt+lo:pt+hi].astype(float)
            value = np.sum(ref*window)/max(1.e-12, np.linalg.norm(ref)*np.linalg.norm(window))
            if value > best[0]:
                best = (float(value), pt)
        if best[0] >= .91:
            hits.append(best)
    yield from sorted(hits, reverse=True)


def _repeated(x, y, frame, h, rate, power):
    from .pulse_masked import _confirm
    from .pulse_foreground import _correlation

    # Only remove an established repeating background for measurement.
    # Never use the new strike itself to select, shift or scale a reference.
    all_matches = []
    cut = h-round(.003*rate)
    training = slice(h-round(.015*rate), cut)
    holdout = slice(cut, h-round(.0005*rate))
    a = x[frame-h:frame+h].astype(float)
    b = y[frame-h:frame+h].astype(float)
    for score, pt in _similar_beds(x, frame, rate):
        if np.mean(y[pt-round(.006*rate):pt+round(.015*rate)].astype(float)**2) > .02*power:
            # A simultaneous stroke in the reference makes it unsuitable.
            continue
        peer = x[pt-h:pt+h].astype(float)
        gain = np.sum(a[training]*peer[training], axis=0)/np.maximum(
            np.sum(peer[training]**2, axis=0), 1.e-12)
        if min(gain) < .6 or max(gain) > 1.5:
            return None
        background = peer*gain
        held = _correlation(a[holdout], background[holdout])
        if held < .89:
            return None
        residual = a-background
        if np.mean(residual[holdout]**2) > .5*power:
            return None
        check = _confirm(residual, b, h, rate)
        if len(check) < 2 or min(v["min_correlation"] for v in check.values()) < .8:
            return None
        all_matches.append(dict(relative_samples=int(pt-frame), earlier_correlation=score,
                                held_correlation=held, gains=gain.tolist(), matches=check))
        if len(all_matches) == 2:
            return all_matches
    return None


def verify_bass(x, y, frame, rate):
    """Collect new evidence only for a clear, isolated low-frequency burst."""
    from .pulse_masked import _probe

    h = round(.068*rate)
    if frame < h or frame+h > len(x) or len(x) != len(y):
        return {}
    a, b = [s[frame-h:frame+h].astype(float) for s in (x, y)]
    body = b[h:h+round(.015*rate)]
    power = np.mean(body**2)
    previous = b[h-round(.008*rate):h-round(.0007*rate)]
    if power < max(1.e-5, 25*np.mean(previous**2)):
        return {}
    energy = (abs(np.fft.rfft(body, n=rate//10, axis=0))**2).sum(axis=1)
    if not 3 <= np.argmax(energy) <= 28 or energy[:40].sum() < .85*energy.sum():
        return {}
    found = {}
    for mode, u, v in _bass_views(a, b, h, rate):
        proof = _probe(u, v, h, rate) or _probe(u, v, h, rate, weighted=True)
        if not proof:
            continue
        found[mode] = dict(view=mode, lag_samples=[p[0] for p in proof],
                           min_correlation=round(min(p[1] for p in proof), 6),
                           min_margin=round(min(p[2] for p in proof), 6))
        if len(found) == 2:
            if np.ptp([np.median(v["lag_samples"]) for v in found.values()])*1.e6 <= 100*rate:
                return found
            break
    if np.mean(a[h-round(.015*rate):h]**2) < .15*power:
        return {}
    matches = _repeated(x, y, frame, h, rate, power)
    if not matches:
        return {}
    result = {}
    for i, ref in enumerate(matches):
        views = list(ref["matches"].values())
        name = f"observed_bed_{i+1}"
        result[name] = dict(view=name, lag_samples=views[0]["lag_samples"],
                            min_correlation=min(v["min_correlation"] for v in views),
                            min_margin=min(v["min_margin"] for v in views), proof=ref)
    return result


def _delayed_views(x, y, h, rate):
    """Background prediction across the attack, plus shorter causal lags.

    Delay resolution ranges from the first lobe to the full attack. The
    same causal filter is used for both waveforms. Two projections of the
    same fitted model never count as separate votes.
    """
    from .pulse_masked import _background, _spatial

    yield "long_bed", "predicted_bed", _background(x, h, rate, .032), y
    for duration, lag, kind in ((.024, .010, "stereo"), (.012, .0025, "stereo"),
                                (.016, .0025, "low"), (.016, .00375, "stereo"),
                                (.012, .005, "axis"), (.016, 0., "sparse")):
        name = "predict_" + str(round(lag*1e6))
        if lag:
            a, b = _joint_prediction(x, y, h, rate, duration, 1, round(lag*rate))
        else:
            a, b = _joint_prediction(x, y, h, rate, duration, 5, 1)
        if kind == "axis":
            w = _spatial(a, b, h, rate)
            a, b = (a@w)[:, None], (b@w)[:, None]
        if kind == "low":
            sos = butter(2, 850, fs=rate, output="sos")
            a, b = (sosfilt(sos, t, axis=0) for t in (a, b))
        yield name+"_"+kind, name, a, b


def verify_resonance(x, y, frame, rate):
    """Very clear, nearly tonal stroke partly obscured by pitched music."""
    from .pulse_masked import _probe

    h = round(.068*rate)
    if frame < h or frame+h > len(x) or len(x) != len(y):
        return {}
    a, b = [s[frame-h:frame+h].astype(float) for s in (x, y)]
    body = b[h:h+round(.015*rate)]
    prior = b[h-round(.008*rate):h-round(.0007*rate)]
    if np.mean(body**2) < max(1.e-5, 100*np.mean(prior**2)):
        return {}
    energy = (abs(np.fft.rfft(body, n=rate//10, axis=0))**2).sum(axis=1)
    peak = int(np.argmax(energy))
    if not 3 <= peak <= 140 or energy[max(0, peak-12):peak+13].sum() < .85*energy.sum():
        return {}
    if peak > 28:
        views = ((name, name, u, v) for name, u, v in _bass_views(a, b, h, rate))
    else:
        views = _delayed_views(a, b, h, rate)
    found = []
    for name, mode, u, v in views:
        proof = _probe(u, v, h, rate) or _probe(u, v, h, rate, weighted=True)
        if not proof or min(p[1] for p in proof) < .80:
            continue
        lags = [p[0] for p in proof]
        item = dict(view=name, lag_samples=lags,
                    min_correlation=round(min(p[1] for p in proof), 6),
                    min_margin=round(min(p[2] for p in proof), 6))
        for prev_mode, other in found:
            if prev_mode == mode:
                continue
            d = np.median(lags)-np.median(other["lag_samples"])
            if abs(d)*1.e6 <= 100*rate:
                return {other["view"]: other, name: item}
        found.append((mode, item))
    return {}
