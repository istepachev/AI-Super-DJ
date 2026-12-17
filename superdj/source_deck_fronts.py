"""Source-referenced attack timing on a stretched two-channel deck.

Coordinates are local to the decoded source and output streams, respectively.
The supplied clocks are search centres only. Never count an empty slot as a hit.
"""
from __future__ import annotations

import numpy as np


def _change(x):
    return np.diff(x.astype(np.float64), axis=0, prepend=x[:1])


def _match(span, ref, separation):
    """Normalized stereo correlation, retaining competitors outside a peak."""
    cumulative = np.r_[0., np.cumsum(np.sum(span * span, axis=1))]
    power = np.maximum(0., cumulative[len(ref):] - cumulative[:-len(ref)])
    dot = sum(np.correlate(s, r, 'valid') for s, r in zip(span.T, ref.T))
    score = dot / np.sqrt(power * np.sum(ref**2) + 1e-20)
    at = int(np.argmax(score))
    alternate = np.max(score[np.abs(np.arange(len(score)) - at) > separation], initial=0.)
    return at, float(score[at]), float(alternate)


def _bright(window, rate):
    """Detect the front of a noise-like transient, including a hat without a kick."""
    p = np.mean(window**2, axis=1)
    cs = np.r_[0., np.cumsum(p)]
    h = round(.0016 * rate)
    r = round(.010 * rate)
    mid = len(p) // 2
    pos = np.arange(mid - r, mid + r + 1)
    leading = (cs[pos + h] - cs[pos]) / h
    prior = (cs[pos] - cs[pos - 2*h]) / (2*h)
    floor = max(1e-12, .018 * leading.max())
    ratio = (leading + floor) / (prior + floor)
    background = np.percentile(p[:mid - r], 65)
    quality = np.where(leading >= max(6*background, .17*leading.max(), 1.e-10), ratio, 0)
    j = int(np.argmax(quality))
    if quality[j] < 5. or j in (0, len(pos)-1):
        return None
    # Change point of the unsmoothed stereo derivative. Find the first
    # sample which starts a sustained rise without window group delay.
    k = pos[j]
    q = np.arange(k - h//2, k + h//2 + 1)
    step = (leading[j] - prior[j]) / np.log((leading[j]+floor)/(prior[j]+floor)) - floor
    t = int(q[np.argmin(cs[q] - step*q)])
    # If the attack rises from a quiet floor, the first step may be
    # followed by several identical samples. The likelihood maximum alone
    # then points to a later step inside the same transient.
    baseline = np.mean(p[t-2*h:t-h])
    if baseline < leading[j]*1e-4:
        start = t-h
        departures = np.flatnonzero(p[start:t+1] > max(36*baseline, .01*leading[j]))
        if len(departures):
            t = start + int(departures[0])
    return t, float(quality[j])


def _transport(source, output, s, rate):
    """Require two independent-duration matches of the same original attack."""
    mid = len(output)//2
    r = round(.011*rate)
    sep = round(.00045*rate)
    hits = []
    for seconds in (.004, .011):
        pre, post = round(.0007*rate), round(seconds*rate)
        ref = source[s-pre:s+post]
        roi = output[mid-r-pre:mid+r+post]
        pos, score, other = _match(roi, ref, sep)
        if score < .65 or score < other+.08 or pos in (0, 2*r):
            return None
        hits.append((pos-r, score))
    if abs(hits[0][0] - hits[1][0]) > max(1, round(.00005*rate)):
        return None
    return hits[0][0], min(q for _, q in hits)


def _recur(frames, sources, rate):
    """Match masked fronts against other bars, requiring a unique multi-bar vote."""
    width = round(.007 * rate)
    pre, rad = round(.0008 * rate), round(.006 * rate)
    families = {}
    for i, patch in enumerate(sources):
        if patch is None or i in frames:
            continue
        mid = len(patch)//2
        span = patch[mid-rad-pre:mid+rad+width]
        matches = []
        for j, t in frames.items():
            if abs(i-j) > 40 or j//4 == i//4:
                continue
            ref = sources[j][t-pre:t+width]
            pos, score, other = _match(span, ref, round(.0005*rate))
            if score >= .40 and score >= other + .10 and pos not in (0, 2*rad):
                matches.append((pos-rad, score, j))
        if not matches:
            continue
        votes = np.array([m[0] for m in matches])
        group = np.abs(votes[:,None] - votes) <= max(2, round(.00018*rate))
        accepted = [m for m, keep in zip(matches, group[group.sum(1).argmax()]) if keep]
        if len({m[2]//4 for m in accepted}) < 2 or len(accepted) < .75*len(matches):
            continue
        families[i] = (mid+int(round(np.median([m[0] for m in accepted]))), len(accepted))
    return families


def _repeated_edge(native, seeds, i, rate):
    """Distinguish a small precursor from the repeated attack in the source."""
    s = seeds[i]
    pre, post = round(.0011*rate), round(.0073*rate)
    radius = round(.0022*rate)
    tol = round(.00018*rate)
    span = native[i][s-pre-radius:s+post+radius]
    matches = []
    for j in sorted(seeds, key=lambda n: abs(n-i)):
        if abs(i-j) > 40 or j//4 == i//4:
            continue
        t = seeds[j]
        pos, score, other = _match(span, native[j][t-pre:t+post], round(.0005*rate))
        if score >= .55 and score >= other + .15:
            matches.append((pos-radius, j//4))
    if len(matches) < 8:
        return None
    shift = int(round(np.median([lag for lag, _ in matches])))
    group = [bar for lag, bar in matches if abs(lag-shift) <= tol]
    if (shift <= round(.00035*rate) or shift >= radius or
            len(set(group)) < 3 or len(group) < .80*len(matches)):
        return None
    # A shift is admissible only when the recurrent waveform is stronger
    # than the preceding click and an independently matching deck exists.
    power = np.mean(native[i]**2, axis=1)
    if np.mean(power[s+shift:s+2*shift]) <= 2*np.mean(power[s:s+shift]):
        return None
    return s+shift, len(set(group))


def _masked_transfer(src, dst, seeds, native, index, onset, rate):
    """Short attack under a changing background: cross-bar and mid-band checks."""
    from scipy.signal import butter, sosfiltfilt
    if rate < 16000:
        return None
    mid = len(src)//2
    radius = round(.010*rate)
    sep, tol = round(.00045*rate), round(.00018*rate)
    pre = round(.00072*rate)
    votes = []
    for seconds in (.0035, .0055):
        width = round(seconds*rate)
        span = dst[mid-radius-pre:mid+radius+width]
        matches = []
        for j, t in seeds.items():
            if abs(index-j) > 40 or j//4 == index//4:
                continue
            ref = native[j][t-pre:t+width]
            pos, score, other = _match(span, ref, sep)
            if score >= .30 and score >= other + .09:
                matches.append((pos-radius, j//4))
        if len(matches) < 8:
            return None
        median = int(round(np.median([m[0] for m in matches])))
        group = [bar for lag, bar in matches if abs(lag-median) <= tol]
        if len(set(group)) < 3 or len(group) < .75*len(matches):
            return None
        votes.append(median)
    if abs(votes[0]-votes[1]) > tol:
        return None
    sos = butter(3, (180, 2800), btype='bandpass', fs=rate, output='sos')
    a, b = [sosfiltfilt(sos, np.cumsum(z, axis=0), axis=0) for z in (src, dst)]
    for seconds in (.004, .0055):
        width = round(seconds*rate)
        pos, score, other = _match(b[mid-radius-pre:mid+radius+width],
                                   a[onset-pre:onset+width], sep)
        if score < .70 or score < other+.15 or abs(pos-radius-votes[0]) > tol:
            return None
    return dict(offset=votes[0], method='masked_reference', matched_offset=pos-radius,
                mid_correlation=round(score, 6), supporting_bars=len(set(group)))


def _dual_front(source, output, rate, detect):
    """Independent high-prominence causal onsets and raw waveform identity."""
    from scipy.signal import butter, sosfiltfilt
    from scipy.ndimage import uniform_filter1d
    hits = []
    for patch in (source, output):
        x = patch.mean(axis=1)
        mid = len(x)//2
        y = sosfiltfilt(butter(3, (180, 1200), btype='bandpass', fs=rate, output='sos'), x)
        energy = uniform_filter1d(y*y, round(.002*rate))
        lag = round(.008*rate)
        nov = np.maximum(energy-np.r_[np.zeros(lag), energy[:-lag]], 0)
        radius = round(.011*rate)
        peak = int(np.argmax(nov[mid-radius:mid+radius]))+mid-radius
        base = np.percentile(nov[mid-round(.05*rate):mid-radius], 80)
        if nov[peak] < max(1e-10, 15*base):
            return None
        hit = (detect(x, rate, peak/rate) or {}).get('raw_onset_sample')
        if hit is None or abs(hit-mid) > round(.010*rate):
            return None
        hits.append(int(hit))
    fit = _transport(_change(source), _change(output), hits[0], rate)
    if fit is None or fit[1] < .90 or abs(fit[0]+mid-hits[1]) > round(.00015*rate):
        return None
    return dict(offset=hits[1]-mid, native_offset=hits[0]-mid,
                method='dual_causal', correlation=round(fit[1], 6))


def _local_witness(patch, rate, detect):
    """Require a stable causal front across a majority of search origins."""
    from collections import Counter
    mid = len(patch)//2
    mono = patch.mean(axis=1)
    votes = Counter()
    starts = np.rint(np.linspace(-.011*rate, .011*rate, 49)).astype(int)
    for k in starts:
        hit = (detect(mono, rate, (mid+int(k))/rate) or {}).get('raw_onset_sample')
        if hit is not None and abs(int(hit)-mid) <= round(.010*rate):
            votes[int(hit)-mid] += 1
    if not votes:
        return None
    t, count = votes.most_common(1)[0]
    return t if count > len(starts)//2 and count >= .8*sum(votes.values()) else None


def _band_witness(source, output, rate, detect):
    """Corroborate a locally masked attack using the original front, never a peak."""
    from scipy.signal import butter, sosfiltfilt
    s = _local_witness(source, rate, detect)
    if s is None:
        return None
    anchor = _local_witness(output, rate, detect)
    estimates = []
    for high in (2800, 4000 if anchor is not None else 6000):
        filt = butter(3, (180, high), btype='bandpass', fs=rate, output='sos')
        a, b = [sosfiltfilt(filt, x, axis=0) for x in (source, output)]
        hit = _transport(a, b, len(a)//2+s, rate)
        if hit is None:
            return None
        estimates.append(hit)
    t, score = estimates[0]
    u, score2 = estimates[1]
    if abs(t-u) > max(2, round(.00007*rate)) or score < .80:
        return None
    if anchor is not None:
        if abs(t-anchor) > round(.00020*rate):
            return None
        t = anchor
    elif score2 < .80:
        return None
    if abs(t) > round(.010*rate):
        return None
    return dict(offset=int(t), native_offset=int(s),
                method='causal_local' if anchor is not None else 'source_template',
                band_scores=[round(score, 6), round(score2, 6)])


def measure_deck_fronts(source, deck, source_frames, deck_frames, rate, primary=None, *,
                        causal_front=None):
    """Measure each beat, including slots missed by a kick-only observation.

    Inputs use the same sample rate. Pass one centre per beat (no closing
    boundary). 'primary' is fresh independently corroborated PCM evidence,
    mapping zero-based beat index to absolute *observed* output frame.
    A clock position alone must never be supplied as an observation.
    Optional causal_front(mono, rate, seconds) returns a dict containing
    raw_onset_sample or None. It is consulted only for unresolved beats.
    """
    if not isinstance(rate, (int, np.integer)) or rate < 8000:
        raise ValueError('Expected an integer audio sample rate')
    if len(source_frames) != len(deck_frames) or not len(deck_frames):
        raise ValueError('Expected paired source and deck clocks')
    radius = round(.033 * rate)

    def patches(audio, clock):
        if (audio.ndim != 2 or audio.shape[1] != 2 or np.asarray(clock).ndim != 1
                or np.asarray(clock).dtype.kind not in 'iu'
                or any(not 0 <= t < len(audio) for t in clock)
                or any(b <= a for a, b in zip(clock, clock[1:]))):
            raise ValueError('Expected stereo PCM and increasing integer sample centres')
        result = []
        for k in map(int, clock):
            if k < radius or k + radius > len(audio):
                result.append(None)
                continue
            patch = audio[k-radius:k+radius]
            if not np.isfinite(patch).all():
                raise ValueError('Non-finite PCM in measurement window')
            result.append(_change(patch))
        return result

    native = patches(source, source_frames)
    rendered = patches(deck, deck_frames)
    seeds = {i: event[0] for i, patch in enumerate(native)
             if patch is not None and (event := _bright(patch, rate))}
    masked = _recur(seeds, native, rate)
    results = []
    for i, (src, dst) in enumerate(zip(native, rendered)):
        target = int(deck_frames[i])
        row = dict(index=i, target=target, offset=None, method='unobserved')
        results.append(row)
        if src is None or dst is None:
            row['method'] = 'insufficient_context'
            continue
        if primary is not None and i in primary:
            if type(primary[i]) is not int or abs(primary[i]-target) > round(.010*rate):
                raise ValueError('Invalid primary front')
            if np.any(src) and np.any(dst):
                row.update(offset=primary[i]-target, method='primary')
        if i not in seeds and i not in masked:
            continue
        s = seeds[i] if i in seeds else masked[i][0]
        fit = _transport(src, dst, s, rate)
        if fit is None:
            if i in masked and row['offset'] is None:
                evidence = _masked_transfer(src, dst, seeds, native, i, s, rate)
                if evidence is not None:
                    row.update(evidence, source_front=int(source_frames[i])+s-radius)
            continue
        lag, score = fit
        row.update(source_front=int(source_frames[i])+s-radius,
                   correlation=round(score, 6), matched_offset=lag)
        if i in seeds:
            event = _bright(dst, rate)
            if event is None or abs(event[0]-radius-lag) > round(.00023*rate):
                continue
            lag = event[0]-radius
        else:
            row['support'] = masked[i][1]
        if i in seeds and row['offset'] is None:
            repeated = _repeated_edge(native, seeds, i, rate)
            if repeated is not None:
                refined, bars = repeated
                confirmation = _transport(src, dst, refined, rate)
                if (confirmation and abs(confirmation[0]) <= round(.010*rate)
                        and abs(confirmation[0]-fit[0]-(refined-s)) <= round(.00015*rate)):
                    row.update(method='recurring_after_precursor', offset=confirmation[0],
                               source_front=int(source_frames[i])+refined-radius, supporting_bars=bars,
                               correlation=round(confirmation[1], 6), matched_offset=confirmation[0],
                               precursor_offset=lag)
                    continue
        # Never move an independent kick to a competing hat or snare.
        if row['offset'] is not None and abs(lag-row['offset']) > round(.00035*rate):
            row['competing_offset'] = lag
            continue
        if abs(lag) <= round(.010*rate):
            row.update(offset=lag, method='bright' if i in seeds else 'recurring')
    if causal_front is not None and rate >= 16000:
        radius = round(.090*rate)
        for row in results:
            if row['method'] != 'unobserved':
                continue
            i = row['index']
            left, right = int(source_frames[i]), int(deck_frames[i])
            if min(left, right, len(source)-left, len(deck)-right) < radius:
                continue
            pair = source[left-radius:left+radius], deck[right-radius:right+radius]
            if not all(np.isfinite(p).all() for p in pair):
                raise ValueError('Non-finite PCM in corroboration window')
            support = (_dual_front(*pair, rate, causal_front)
                       or _band_witness(*pair, rate, causal_front))
            if support is not None:
                row.update(support)
                row['source_front'] = left+row.pop('native_offset')
    return results


def paired_fronts(a, b):
    """Keep the original denominator and the sign. Positive means A is late."""
    if len(a) != len(b) or not a:
        raise ValueError('Need two complete attack tables')
    pairs = []
    for i, (x, y) in enumerate(zip(a, b)):
        if (x['index'] != i or y['index'] != i or
                x['target']-a[0]['target'] != y['target']-b[0]['target']):
            raise ValueError('Mismatched beat clocks')
        left, right = x['offset'], y['offset']
        delta = None if left is None or right is None else left-right
        pairs.append(dict(beat=f'{1+i//4}.{1+i%4}', a=left, b=right, a_minus_b=delta))
    return pairs


def align_review_deck(deck, rows, rate, lock_samples):
    """Apply the engine's integer stereo transport to a new review candidate.

    Keep unmeasured beats pinned to their current audio, but never treat these
    guard positions as observations. The caller must remeasure the exported
    candidate and check the actual mix before accepting the result.
    """
    if not rows or any(row['index'] != i for i, row in enumerate(rows)):
        raise ValueError('Expected an ordered, complete observation table')
    margin = round(.010*rate)
    anchors = []
    previous = -1
    for row in rows:
        k, off = row['target'], row['offset']
        if (type(k) is not int or not previous < k < len(deck)
                or off is not None and (type(off) is not int or abs(off) > margin)):
            raise ValueError('Invalid sample coordinates')
        previous = k
        if k < margin or k+margin >= len(deck):
            if off:
                raise ValueError('Insufficient edge context')
            continue
        anchors.append((k+(off or 0), k))
    output, joins = lock_samples(deck.copy(), rate, anchors, maximum_shift_seconds=.010)
    if (output.shape != deck.shape or not np.isfinite(output).all()
            or np.max(np.abs(output)) >= 1):
        raise ValueError('Invalid candidate PCM')
    for s, t in anchors:
        if not np.array_equal(output[t-margin:t+margin], deck[s-margin:s+margin]):
            raise ValueError('Stereo attack neighbourhood changed')
    return output, joins
