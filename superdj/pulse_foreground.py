"""Check a quiet attack obscured by the previous stroke.

The clock supplies open search cells only. Test the two stereo signals on
their shared sample axis. Preserve existing evidence for every refinement.
No predicted audio or model output is substituted for recorded samples.
"""
from copy import deepcopy

import numpy as np

from .pulse_ramp import _backtrack
from .review_percussion import _check_inputs


def _contrast(layer, lo, hi, rate, *, sustained=False):
    """Find a unique rise with decay, in level or high-frequency energy."""
    step = round(.00025*rate)
    pad = round(.002*rate)
    pos = np.arange(lo-pad, hi+pad+1, step)
    before, rise = round(.006*rate), round(.005*rate)
    late, end = round(.018*rate), round(.023*rate)
    if sustained:
        late, end = round(.029*rate), round(.037*rate)
    start = int(pos[0]-before)
    raw = layer[start:int(pos[-1])+end].astype(float)
    slope = np.diff(raw, axis=0, prepend=raw[:1])*(rate/48000)
    p = pos-start
    scores = []
    for sig, floor in ((raw, 1.e-5), (slope, 2.e-6)):
        energy = np.r_[0., np.cumsum((sig*sig).mean(axis=1))]
        prior = (energy[p]-energy[p-before])/before
        burst = np.maximum(0., (energy[p+rise]-energy[p])/rise)
        decay = (energy[p+end]-energy[p+late])/(end-late)
        valid = (burst > np.maximum(floor, prior*5)) & (burst > 2.8*decay)
        if sustained:
            valid &= burst > prior*100
        contrast = burst**.6/(prior/(burst+1.e-12)+.0025)
        scores.append(np.where(valid, contrast, 0.))
    score = np.maximum(*scores)
    best = score.argmax()
    if not score[best] or np.any((score > .45*score[best]) &
                                  (abs(pos-pos[best]) > .013*rate)):
        return None
    return int(pos[best])


def _innovation(signal, at, rate, span):
    # Fit independently to each channel. The last regressor precedes
    # the coarse onset by 2.5 ms even at the end of the scoring window.
    start = at-round(span*rate)
    split = at-round(.002*rate)
    right = at+round(.0035*rate)
    taps = np.unique(np.rint(np.linspace(0, .0035*rate, 28)).astype(int))
    offsets = round(.006*rate)+taps
    frames = np.arange(start, right)
    past = signal[frames[:, None]-offsets].astype(float)
    residual = signal[frames].astype(float)
    train = slice(0, split-start, max(1, rate//24000))
    for ch in (0, 1):
        fit = past[train, :, ch]
        gram = fit.T@fit
        gram.flat[::len(gram)+1] += max(1.e-9, np.trace(gram)*.000012)
        weights = np.linalg.solve(gram, fit.T@residual[train, ch])
        residual[:, ch] -= past[:, :, ch]@weights
    return residual[at-start-round(.004*rate):]


def _crossing(signal, rate):
    ref = round(.002*rate)
    noise = np.sqrt(np.maximum(np.mean(signal[:ref]**2, axis=0), 1.e-10))
    ratio = np.max(abs(signal)/noise, axis=1)
    times = np.flatnonzero(ratio[ref:] >= 5.5)+ref
    if not len(times):
        return None
    k = int(times[0])
    if k < ref+round(.0003*rate) or k > round(.0055*rate):
        return None
    if np.mean(ratio[k:k+round(.002*rate)] > 6) < .5:
        return None
    return k


def _correlation(a, b):
    return float(np.sum(a*b)/max(1.e-15, np.linalg.norm(a)*np.linalg.norm(b)))


def _fit(x, y, at, rate, span):
    a, b = [_innovation(v, at, rate, span) for v in (x, y)]
    times = [_crossing(v, rate) for v in (a, b)]
    if None in times or abs(times[0]-times[1]) > round(.00027*rate):
        return None
    first = min(times)
    corr = 1.
    for duration in (.0015, .003):
        region = slice(first, first+round(duration*rate))
        score = _correlation(a[region], b[region])
        if score < .94:
            return None
        corr = min(corr, score)
    return times, corr, (a, b)


def _tonal(x, y, at, rate, *, short_context=False, upper=False):
    long = _fit(x, y, at, rate, .013 if short_context or upper else .018)
    if not long:
        return None
    other = _fit(x, y, at, rate, .008 if upper else .011)
    if not other and not (short_context or upper):
        other = _fit(x, y, at, rate, .026)
    if not other:
        return None
    times = sorted(other[0]+long[0])
    if times[-1]-times[0] > round(.00027*rate):
        return None
    first = times[1] if times[1]-times[0] > round(.0001*rate) else times[0]
    start = at-round(.004*rate)
    body = y[at:at+round(.016*rate)]
    shape = [_backtrack(z, first, rate, body=body) for _, _, z in (other, long)]
    if abs(shape[0]-shape[1]) <= max(1, round(.0001*rate)):
        first = max(shape)
    return (first+start, dict(method='local_prediction',
                              crossings=[k+start for k in times],
                              spread_samples=times[-1]-times[0],
                              stereo_correlation=min(other[1], long[1])))


def _change(signal, centre, rate):
    """Profile the variance of a noisy attack at each feasible sample.

    A ramp in noise energy has no single phase to track. Compare a short
    ramp, a longer ramp and an abrupt change against measured prior noise.
    """
    lo = centre-round(.001*rate)
    ticks = np.arange(lo, centre+round(.0012*rate))
    values = signal[ticks]
    candidates = np.arange(lo, centre+round(.00075*rate))
    age = np.maximum(0, ticks[None, :]-candidates[:, None]+1)
    excess = np.sum((values**2-1)*(age > 0), axis=1)
    best = None
    for shape in (age, np.minimum(age, round(rate*.0003)), np.minimum(age, 1)):
        scale = np.maximum(0., excess/np.sum(shape*shape, axis=1))
        var = 1.+(shape**2)*scale[:, None]
        loss = (np.log(var)+values**2/var).sum(axis=1)
        i = int(loss.argmin())
        if best is None or loss[i] < best[0]:
            best = loss[i], int(candidates[i])
    if best[1] <= lo or best[1] >= candidates[-1]:
        return None
    return best[1]


def _broadband(x, y, at, rate):
    h = round(.004*rate)
    slopes = [np.diff(v[at-h-1:at+h].astype(float), axis=0) for v in (x, y)]
    region = slice(h, h+round(.002*rate))
    corr = _correlation(slopes[0][region], slopes[1][region])
    if corr < .94:
        return None
    before = round(.0025*rate)
    history = np.column_stack(slopes)
    floor = np.sqrt(np.maximum(np.mean(history[:before]**2, axis=0), 1.e-10))
    z = history/floor
    burst = z[region]
    eigen, direction = np.linalg.eigh(burst.T@burst)
    if eigen[-1] < .96*eigen.sum():
        return None
    pulse = z@direction[:, -1]
    pulse /= max(1.e-4, np.mean(pulse[:before]**2)**.5)
    # Reject tones with a repeatable phase. Require activity in both
    # recordings at this exact alignment, including for anti-phase audio.
    lags = np.arange(round(.0002*rate), round(.001*rate))
    q = pulse[region]
    if (np.max(abs(np.correlate(q, q, mode='full')[len(q)-1+lags])) > .5*(q@q)
            or np.mean(q[:-1]*q[1:] < 0) < .35):
        return None
    hit = _change(pulse, h, rate)
    if hit is None:
        return None
    # A noisy pickup in the mixture can win the variance fit roughly a
    # millisecond before the drum. Its first 400 us must contain a real
    # rise in the layer too. A later loud body is insufficient here.
    power = (slopes[1]*slopes[1]).mean(axis=1)
    if np.mean(power[hit:hit+round(.0004*rate)]) < 6*max(1.e-10, np.mean(power[:hit])):
        return None
    for s in slopes:
        energy = (s*s).mean(axis=1)
        early = np.mean(energy[hit:hit+round(.0015*rate)])
        if early < max(1.e-6, 12*np.mean(energy[:hit])):
            return None
    return hit+at-h, dict(method='noise_change', stereo_correlation=corr)


def _separate_rise(x, y, frame, rate):
    """Check the actual energy step, independent of either prediction."""
    w = round(.005*rate)
    for signal in (x, y):
        prior = signal[frame-w:frame].astype(float)
        after = signal[frame:frame+w].astype(float)
        if np.mean(after**2) < max(1.e-5, 5*np.mean(prior**2)):
            return False
    return True


def _short_context(x, y, at, rate):
    # The longer fit can straddle the previous note's release. A shorter
    # prediction can only supply evidence when both original recordings
    # exhibit a separate rise and both fits agree in phase.
    hit = _tonal(x, y, at, rate, short_context=True)
    if (not hit or hit[1]['stereo_correlation'] < .98 or
            not _separate_rise(x, y, hit[0], rate)):
        return None
    hit[1]['method'] = 'short_prediction'
    return hit


def _slope_rise(x, y, frame, rate, *, gain=10.):
    """A hat or snare can start while the preceding bass is still loud."""
    for seconds in (.003, .005):
        w = round(seconds*rate)
        bursts = []
        for signal in (x, y):
            slope = np.diff(signal[frame-w-1:frame+w].astype(float), axis=0)
            if np.mean(slope[w:]**2) < max(2.e-6, gain*np.mean(slope[:w]**2)):
                return False
            bursts.append(slope[w:])
        if _correlation(*bursts) < .94:
            return False
    return True


def _select(x, y, lo, hi, rate):
    at = _contrast(y, lo, hi, rate)
    if at is None:
        return None
    guard = round(.001*rate)
    hit = _broadband(x, y, at, rate)
    if hit and lo+guard <= hit[0] <= hi-guard:
        return hit
    hit = _tonal(x, y, at, rate) or _short_context(x, y, at, rate)
    if hit and lo+guard <= hit[0] <= hi-guard:
        return hit
    hit = _tonal(x, y, at, rate, upper=True)
    if (hit and lo+guard <= hit[0] <= hi-guard
            and _slope_rise(x, y, hit[0], rate)):
        hit[1]['method'] = 'upper_prediction'
        return hit
    return None


def _spacing(x, y, lo, hi, rate, rows, i, frame, proof, origin):
    for j in (i-1, i+1):
        if not 0 <= j < len(rows) or rows[j].get('frame') is None:
            continue
        neighbour = rows[j]['frame']
        gap = (frame-neighbour)*(i-j)
        if gap >= round(.026*rate):
            continue
        if not rows[j].get('event') or gap < round(.016*rate):
            return False
        prior = rows[i].get('frame')
        if ((proof['method'] == 'upper_prediction' and
                proof['stereo_correlation'] >= .98 and prior is None) or
                (proof['method'] == 'noise_change' and prior is not None and
                 abs(prior-frame) <= .001*rate and proof['stereo_correlation'] >= .98 and
                 _slope_rise(x, y, frame-origin, rate, gain=30.))):
            proof['close_pair'] = True
            continue
        if prior is not None:
            if (abs(prior-neighbour) >= round(.026*rate) or
                    proof.get('spread_samples', rate) > round(.0001*rate)):
                return False
        else:
            # For a previously missing stroke require two context lengths,
            # the same position and a fresh physical rise in both signals.
            if proof['method'] != 'local_prediction':
                return False
            peak = _contrast(y, lo, hi, rate)
            fresh = _short_context(x, y, peak, rate)
            if (fresh is None or abs(fresh[0]+origin-frame) > round(.0001*rate)
                    or not _separate_rise(x, y, frame-origin, rate)):
                return False
            proof['short_crossings'] = [t+origin-frame for t in fresh[1]['crossings']]
        # Keep the observations separate from eligible stretch handles.
        proof['close_pair'] = True
    return True


def _refinable(row, frame, proof, rate, drum_start):
    prior = row.get('frame')
    if prior is None:
        return not row.get('event')
    prior -= int(drum_start)
    method = row['reason']
    if method in ('causal_edge', 'joint_break') and proof['method'] != 'noise_change':
        return False
    if not row.get('event') or abs(frame-prior) > round(.006*rate):
        return False
    # Preserve a measured early ramp over a later threshold crossing.
    if method == 'verified_ramp' and frame > prior:
        return (frame-prior > round(rate*.00026) and
                (proof['method'] == 'noise_change' or frame != min(proof['crossings'])))
    return abs(frame-prior) > round(rate*.00014)


def recover_foreground(source, drums, events, rate, *, drum_start=0):
    """Cross-check a new foreground stroke against a changing background."""
    if (not isinstance(drum_start, (int, np.integer)) or drum_start < 0
            or drum_start+len(drums) > len(source)):
        raise ValueError('Invalid percussion crop')
    guides = _check_inputs(source, [r['guide'] for r in events], rate, fast=True)
    _check_inputs(drums, guides-drum_start, rate, fast=True)
    result = deepcopy(events)
    x = source[drum_start:]
    radius, margin = round(.073*rate), round(.040*rate)
    for i, row in enumerate(result):
        at = int(guides[i])
        if (row['slot'] != i or (row.get('event') and
                row.get('frame') != at+row['event']['offset'])):
            raise ValueError('Inconsistent onset or clock')
        if (row.get('manual') or row.get('locked') or (row.get('event') or {}).get('tone_fit')):
            continue
        if row.get('clipped') or row['reason'] in (
                'digital_start', 'local_prediction', 'short_prediction',
                'upper_prediction', 'noise_change'):
            continue
        k = at-drum_start
        left = int(guides[max(1, i)]-guides[max(0, i-1)])
        right = int(guides[min(i+1, len(guides)-1)]-guides[min(i, len(guides)-2)])
        lo, hi = k-min(radius, (left-1)//2), k+min(radius, (right-1)//2)
        if lo < margin or hi+margin > len(drums):
            continue
        hit = _select(x, drums, lo, hi, rate)
        if not hit or not _refinable(row, hit[0], hit[1], rate, drum_start):
            # Positions in the evidence use the crop origin until accepted.
            continue
        frame, proof = hit
        frame += int(drum_start)
        if not _spacing(x, drums, lo, hi, rate, result, i, frame, proof, drum_start):
            continue
        if 'crossings' in proof:
            proof['crossings'] = [p-k for p in proof['crossings']]
        if row.get('event'):
            proof.update(prior=row['event'], prior_frame=int(row['frame']))
        proof['offset'] = int(frame-at)
        row.update(reason=proof['method'], event=proof, frame=int(frame))
    return result
