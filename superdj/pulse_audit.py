"""Independent per-cell stereo timing measurements, before stretching.

A guide defines a search interval, never an observation. No boundary is
inferred from a planned position. Evidence does not authorize a PCM edit.
"""
from functools import lru_cache

import numpy as np
from scipy.signal import butter, sosfiltfilt


@lru_cache(maxsize=32)
def _bank(rate):
    return [butter(3, (a, min(b, .45 * rate)), fs=rate,
                   btype='bandpass', output='sos')
            for a, b in [(30, 170), (180, 1600), (1700, 16000)]]


def _edge(patch, rate, start, stop):
    """A discontinuity following digital silence is observable without filtering."""
    power = np.max(np.abs(patch), axis=1)
    run = round(.012 * rate)
    active = np.flatnonzero(power > 0)
    if not len(active):
        return []
    first = active[np.diff(active, prepend=-1) > run]
    results = []
    for frame in first:
        if start <= frame < stop:
            segment = power[frame:frame+round(.020 * rate)]
            if np.mean(segment ** 2) < 1e-7 or np.count_nonzero(segment) < .001 * rate:
                continue
            # Don't promote a dither speck or pre-echo to an exact leading edge.
            if power[frame] >= .0001 * segment.max():
                results.append(int(frame))
    return results


def _candidate(pcm, filt, rate, start, stop, band):
    """Compare sustained energy, including multiple cycles of low notes."""
    ms = rate / 1000
    size = round((24, 9, 5)[band] * ms)
    stride = max(1, round(.25 * ms))
    t = np.arange(start, stop, stride)
    energy = np.mean(filt*filt, axis=1)
    integral = np.r_[0., np.cumsum(energy)]
    past = (integral[t]-integral[t-size])/size
    post = (integral[t+size]-integral[t])/size
    peak = np.max(post)
    if peak < 1e-7:
        return None
    floor = max(1e-10, peak * .001)
    db = 10*np.log10((post+floor)/(past+floor))
    strength = db + 6*np.log10(np.maximum(post/peak, 1e-8))
    ix = int(np.argmax(strength))
    if db[ix] < (10, 11, 12)[band] or post[ix] < 1e-7 or ix in (0, len(t)-1):
        return None
    anchor = int(t[ix])
    # Refine at audio rate. The search for body energy normally leads
    # the front. A change point is not necessarily a waveform crest.
    before = max(float(past[ix]), floor)
    after = float(post[ix])
    change = (after-before)/np.log(after/before)
    area = np.arange(anchor-size//3, anchor+size)
    frame = int(area[np.argmin(integral[area]-area*change)])
    if not start <= frame < stop:
        return None
    # Demand that the sound keeps growing across multiple subwindows.
    blocks = np.array_split(energy[frame:frame+size], 4)
    if sum(float(np.mean(x)) > before*3 for x in blocks) < 3:
        return None
    # For a clean break use the unfiltered channels to remove pre-ringing.
    radius = round((9, 3, 2)[band]*ms)
    raw = np.max(np.abs(pcm), axis=1)
    base = np.max(raw[anchor-size:anchor-size//3])
    onset = raw[frame-radius:frame+radius]
    if onset.max() > max(15*base, .001):
        edge = np.flatnonzero(onset > max(3*base, .005*onset.max()))
        if len(edge):
            frame += int(edge[0])-radius
    if not start <= frame < stop:
        return None
    return dict(frame=frame, band=('bass', 'mid', 'high')[band],
                rise_db=round(float(db[ix]), 3),
                level_db=round(float(10*np.log10(after)), 3))


def scan_pulses(pcm, ticks, rate, *, beats_per_bar=4, divisions=4, mask=None):
    """Measure on the native clock, with no end boundary or padded cells.

    Supply either quarter notes (divisions=1) or all four cells per beat.
    Keep single-band evidence separate from verified percussion. Digital
    starts identify a PCM edge, not an instrument or a perceptual onset.
    """
    if (not isinstance(rate, (int, np.integer)) or not 16000 <= rate <= 192000
            or not isinstance(beats_per_bar, (int, np.integer)) or beats_per_bar not in (3, 4)
            or not isinstance(divisions, (int, np.integer)) or divisions not in (1, 4)
            or isinstance(divisions, bool)):
        raise ValueError('Invalid sample rate, meter or subdivision')
    t = np.asarray(ticks)
    if (pcm.ndim != 2 or pcm.shape[1] != 2 or pcm.dtype.kind != 'f'
            or t.ndim != 1 or t.dtype.kind not in 'iu' or not len(t)
            or t.min() < 0 or t.max() >= len(pcm) or not np.isfinite(pcm).all()
            or np.any(np.diff(t.astype(np.int64)) < rate*.06)):
        raise ValueError('Invalid PCM or clock')
    if mask is not None:
        # Preserve cell widths, bar phase and original slot numbers.
        mask = np.asarray(mask)
        if mask.shape != t.shape or mask.dtype.kind != 'b':
            raise ValueError('Expected a boolean per clock cell')
    out = []
    radius = round(.115*rate)
    for i, guide in enumerate(t):
        guide = int(guide)
        beat, cell = divmod(i, divisions)
        row = dict(slot=i, bar=1+beat//beats_per_bar, beat=1+beat%beats_per_bar,
                   cell=cell, guide=guide, frame=None, evidence=[], reason='boundary')
        out.append(row)
        if mask is not None and not mask[i]:
            row["reason"] = "not_requested"
            continue
        left, right = max(0, guide-radius), min(len(pcm), guide+radius)
        step = min([.110*rate] + [abs(int(t[j])-guide)
                                  for j in (i-1, i+1) if 0 <= j < len(t)])
        reach = round(.44*step)
        patch = pcm[left:right].astype(float)
        a, b = guide-left-reach, guide-left+reach+1
        if a < .028*rate or len(patch)-b < .049*rate:
            continue
        edges = _edge(patch, rate, a, b)
        bands = []
        for k, sos in enumerate(_bank(rate)):
            hit = _candidate(patch, sosfiltfilt(sos, patch, axis=0), rate, a, b, k)
            if hit:
                hit['frame'] += left
                bands.append(hit)
        row['evidence'] = bands
        row['reason'] = 'no_rise'
        if len(edges) > 1:
            row['reason'] = 'multiple_starts'
        elif len(edges) == 1 and any(abs(h['frame']-left-edges[0]) < .010*rate for h in bands):
            row.update(frame=left+edges[0], reason='digital_start')
        elif bands:
            times = [h['frame'] for h in bands]
            if max(times)-min(times) > .006*rate:
                row['reason'] = 'competing_layers'
            else:
                row.update(frame=min(times), reason='joint_rise' if len(times)>1 else bands[0]['band'])
        if row['frame'] is not None:
            row['offset_samples'] = row['frame']-guide
            row['offset_us'] = row['offset_samples']*1e6/rate
    return out


def _cross_check(source, drums, at, drum_start, rate):
    from .review_witness import support, masked_support

    w = round(.046*rate)
    k = at-drum_start
    if k < w or k+w > len(drums):
        return []
    x, y = source[at-w:at+w], drums[k-w:k+w]
    hits = support(x, y, rate)
    if len(hits) < 2:
        used = {h['band'] for h in hits}
        hits.extend(h for h in masked_support(x, y, rate) if h['band'] not in used)
    return hits


def _dual_rise(source, drums, raw, isolated, drum_start, rate):
    """One vote per non-overlapping band. Never infer the frame of a missing hit."""
    if raw['frame'] is None or isolated['frame'] is None:
        return None
    at = raw['frame']
    if abs(at-isolated['frame']-drum_start) > .0005*rate:
        return None
    if raw['reason'] == isolated['reason'] == 'digital_start' and at == isolated['frame']+drum_start:
        # A silence break has no competing earlier sample. Still require
        # the same nontrivial stereo waveform, not just equal start times.
        w = round(.018*rate)
        x = source[at:at+w].astype(float)
        y = drums[at-drum_start:at-drum_start+w].astype(float)
        if np.sum(x*y) > .99*np.linalg.norm(x)*np.linalg.norm(y):
            return dict(method='digital_start', offset=at-raw['guide'])
        return None
    common = [(a, b) for a in raw['evidence'] for b in isolated['evidence']
              if a['band'] == b['band'] and abs(a['frame']-at) <= .0005*rate
              and abs(b['frame']+drum_start-at) <= .0005*rate
              and min(a['rise_db'], b['rise_db']) >= 12]
    if not common:
        return None
    hits = _cross_check(source, drums, at, drum_start, rate)
    if len(hits) < 2 or np.ptp([h['lag'] for h in hits]) > max(1, round(.0001*rate)):
        return None
    # A long sustained tone can correlate across a separator. Check the
    # leading burst has a short decay or enough broadband support.
    if len(common) == 1:
        band = ('bass', 'mid', 'high').index(common[0][0]['band'])
        if band == 0 or not any(h['band'] >= 2200 for h in hits):
            return None
        w = round(.04*rate)
        for x, pos in ((source, at), (drums, at-drum_start)):
            part = sosfiltfilt(_bank(rate)[band], x[pos-w:pos+w], axis=0)
            burst = np.mean(part[w:w+round(.008*rate)]**2)
            after = np.mean(part[w+round(.020*rate):w+round(.033*rate)]**2)
            if burst < max(1e-8, 2*after):
                return None
    return dict(method='dual_band_rise', offset=at-raw['guide'],
                matches=hits, evidence=common)


def recover_pulses(source, drums, observations, rate, *, drum_start=0, beats_per_bar=4):
    """Add corroborated events and repair pre-ringing inside digital silence."""
    from copy import deepcopy
    ticks = np.asarray([row['guide'] for row in observations])
    if (not isinstance(drum_start, (int, np.integer)) or drum_start < 0
            or drum_start + len(drums) > len(source) or ticks.dtype.kind not in 'iu'
            or len(ticks) % 4 or any(row['slot'] != i for i, row in enumerate(observations))):
        raise ValueError('Incompatible clock or layer')
    raw = scan_pulses(source, ticks, rate, beats_per_bar=beats_per_bar)
    isolated = scan_pulses(drums, ticks.astype(np.int64)-drum_start, rate,
                           beats_per_bar=beats_per_bar)
    result = deepcopy(observations)
    for row, a, b in zip(result, raw, isolated):
        if row.get('clipped') or row.get('manual') or row.get('locked'):
            continue
        existing = row.get('frame')
        if row.get('event') is not None or existing is not None:
            # Zero-phase filters can put an edge *before* the first nonzero
            # sample. Only revise a marker demonstrably inside digital silence.
            if (existing is None or a['reason'] != 'digital_start'
                    or b['reason'] != 'digital_start'
                    or a['frame'] != b['frame'] + drum_start
                    or not 0 < a['frame']-existing <= .004*rate
                    or source[existing:a['frame']].any()):
                continue
        hit = _dual_rise(source, drums, a, b, drum_start, rate)
        if hit:
            if existing is not None:
                hit['prior_frame'] = int(existing)
            row.update(event=hit, reason=hit['method'], frame=a['frame'])
    return result
