"""Locate recurring stereo percussion in a held-out passage.

A smooth shaker does not have a unique first sample. Measure the first
half-amplitude crossing on aligned references from other bars and look for
its signed waveform on the held-out recording. Report the resulting time
as a rhythmic landmark. This module never classifies a source as drums or
alters the supplied clock.
"""
from numbers import Integral

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.ndimage import gaussian_filter1d

from .pulse_bass_tap import _assigned
from .review_families import _mapmany
from .review_percussion import _check_inputs


def _patch(source, at, radius, component):
    indices = np.asarray(at)[:, None]+np.arange(-radius-1, radius)[None, :]
    if component == "left" or component == "right":
        samples = source[indices, int(component == "right")].astype(float)
    else:
        samples = source[indices, 1].astype(float)
        sign = -1 if component == "side" else 1
        samples = .5*(samples+sign*source[indices, 0].astype(float))
    return np.diff(samples, axis=1)


def _neighbours(rows, seeds, meter, rate, window):
    """Match references in different bars, without evaluating the held-out area."""
    ms = rate/1000
    reach = round(ms*20)
    centre = rows.shape[1]//2
    first, last = (centre+round(ms*t) for t in window)
    width = last-first
    tape = rows[:, first-reach:last+reach]
    # The valid region of circular convolution is free of wraparound.
    n = next_fast_len(tape.shape[1], real=True)
    spec = rfft(tape, n=n, axis=1)
    power = np.column_stack((np.zeros(len(tape)), np.cumsum(tape*tape, axis=1)))
    scale = 1/np.sqrt(np.maximum(power[:, width:]-power[:, :-width], 1.e-14))
    for k in seeds:
        ref = rows[k, first:last]
        kernel = rfft(ref[::-1], n=n)
        score = irfft(spec*kernel, n=n, axis=1)[:, width-1:width+2*reach]
        score *= scale/max(np.linalg.norm(ref), 1.e-7)
        pos = np.argmax(score, axis=1)
        value = score[np.arange(len(pos)), pos]
        eligible = np.flatnonzero((value >= .36) & (np.arange(len(rows))//meter != k//meter)
                                  & (abs(pos-reach) < reach-round(ms)))
        if not len(eligible):
            yield k, {}
            continue
        competition = score[eligible].copy()
        typical = np.median(competition, axis=1)
        scale0 = np.median(abs(competition-typical[:, None]), axis=1)
        z = (value[eligible]-typical)/np.maximum(1.e-6, 1.483*scale0)
        competition[abs(pos[eligible, None]-np.arange(2*reach+1)) <= round(ms)] = -1.
        gap = value[eligible]-competition.max(axis=1)
        yield k, {int(p): (int(pos[p]-reach), float(value[p]))
                  for p in eligible[(z > 6) & (gap > .07)]}


def _reference_time(row, rate):
    """Half the peak RMS is one quarter of peak power."""
    ms = rate/1000
    mid = len(row)//2
    env = gaussian_filter1d(row*row, ms)
    top = mid-round(12*ms)
    top += int(np.argmax(env[top:mid+round(14*ms)]))
    if env[top] < 1.e-10:
        return
    lo = max(round(9*ms), top-round(30*ms))
    before = np.flatnonzero(env[lo:top] <= .25*env[top])
    if not len(before):
        return
    first = lo+before[-1]+1
    old = np.mean(env[first-round(ms*9):first-round(ms*4)])
    new = np.mean(env[first:first+round(6*ms)])
    return int(first-mid), float(10*np.log10((new+1.e-12)/(old+1.e-12)))


def _templates(waves, rate):
    mid = waves.shape[1]//2
    core = waves[:, mid-round(.006*rate):mid+round(.015*rate)]
    normalized = waves/np.maximum(np.linalg.norm(core, axis=1, keepdims=True), 1.e-8)
    return np.stack((normalized.mean(0), normalized[::2].mean(0),
                     normalized[1::2].mean(0), np.median(normalized, axis=0)))


def _models(source, refs, meter, rate, component, step):
    radius = round(.048*rate)
    waves = _patch(source, refs, radius+round(.020*rate), component)
    seeds = [j*meter+i for j in range(0, len(refs)//meter, step) for i in range(2)]
    short, long = [dict(_neighbours(waves, seeds, meter, rate, span))
                   for span in ((-5, 12), (-2, 17))]
    candidates = []
    for k in seeds:
        pool = {i: q for i, q in short[k].items() if i in long[k]
                and abs(q[0]-long[k][i][0])*1_000_000 <= 125*rate}
        by_bar = {}
        for i in sorted(pool, key=lambda j: -pool[j][1]):
            by_bar.setdefault(i//meter, i)
        if len(by_bar) < 8:
            continue
        indices = sorted(by_bar.values())
        positions = [int(refs[j])+pool[j][0] for j in indices]
        stack = _patch(source, positions, radius, component)
        times = [_reference_time(p, rate) for p in _templates(stack, rate)]
        if any(t is None or t[1] < 5 for t in times):
            continue
        anchors = [z[0] for z in times]
        if (max(anchors)-min(anchors))*1_000_000 > 250*rate:
            continue
        candidates.append(dict(seed=int(refs[k]), peers=set(pool), positions=positions,
                               offsets=anchors, gains=[z[1] for z in times]))
    candidates.sort(key=lambda m: (-len(m["positions"]), np.ptp(m["offsets"])))
    selected = []
    for model in candidates:
        peers = model["peers"]
        if any(len(peers & q["peers"]) > .45*min(len(peers), len(q["peers"])) for q in selected):
            continue
        selected.append(model)
        if len(selected) == 6:
            break
    return selected


def _whiten(waves, rate):
    size = waves.shape[1]
    spectrum = rfft(waves, axis=1)
    mag = gaussian_filter1d(abs(spectrum)**2, max(1, round(60*size/rate)), axis=1)
    gain = (mag+np.amax(mag, axis=1, keepdims=True)*.001+1.e-14)**(-.4)
    freq = np.arange(spectrum.shape[1])*rate/size
    gain[:, (freq < 500) | (freq > 16000)] = 0.
    return irfft(spectrum*gain, n=size, axis=1)


def _agreement(rows, templates, offsets, rate, original, *, span=.052):
    reach = round(span*rate)
    half = templates.shape[1]//2
    n = rows.shape[1]//2
    tests = []
    for j, left, right in ((0, -3, 8), (0, -5, 13), (0, -2, 15),
                           (1, -4, 12), (2, -4, 12), (3, -4, 12)):
        lo, hi = round(left*rate/1000), round(right*rate/1000)
        at = half+offsets[j]
        kernel = templates[j, at+lo:at+hi]
        if len(kernel) != hi-lo or np.sum(kernel*kernel) <= 1.e-12:
            return
        signal = rows[:, n+lo-reach:n+hi+reach]
        tests.append(_mapmany(signal[:, :, None], kernel[:, None], reach, rate))
    times = np.stack([t[:, 0] for t in tests], axis=1).astype(int)
    score, gap, z = np.min(tests, axis=0)[:, 1:].T
    eligible = ((np.ptp(times, axis=1)*1_000_000 <= 250*rate)
                & (score >= .30) & (gap >= .04) & (z >= 5))
    for i in np.flatnonzero(eligible):
        pos = n+times[i, 0]
        anchor = half+offsets[0]
        # Long shoulders can still correlate when a small central section
        # has been removed. Check the original energy and the central match
        # on three scales, also for spectrally whitened observations.
        local = []
        for before, after in ((.5, .5), (1, 2), (1, 4)):
            l, r = round(before*rate/1000), round(after*rate/1000)
            signal = rows[i, pos-l:pos+r]
            ref = templates[0, anchor-l:anchor+r]
            if np.mean(original[i, pos-l:pos+r]**2) < 1.e-10:
                break
            local.append(float(np.dot(ref, signal)/max(
                1.e-14, np.linalg.norm(ref)*np.linalg.norm(signal))))
        if len(local) != 3:
            continue
        yield int(i), dict(lags=times[i].tolist(), score=float(score[i]),
                           margin=float(gap[i]), significance=float(z[i]), centre=local,
                           strong=bool(score[i] >= .32 and gap[i] >= .06),
                           present=local[0] > .10 and local[1] > .18 and local[2] > .30)


_VIEWS = ("mid", "left", "right", "side")


def _prepare(source, refs, rate, meter, component, step):
    result = []
    for item in _models(source, refs, meter, rate, component, step):
        samples = item["positions"]
        views = {}
        for tag in _VIEWS:
            signature = _templates(_patch(source, samples, round(.048*rate), tag), rate)
            views[tag] = (signature, _whiten(signature, rate))
        evidence = dict(seed=item["seed"], anchors=item["offsets"], gains_db=item["gains"],
                        references=samples)
        result.append((evidence, views))
    return result


def _scan(source, ticks, rate, models):
    radius = round(.10*rate)
    results = {}
    if not models:
        return results
    # Keep memory bounded even at higher native rates.
    width = max(1, round(32*48000/rate))
    for start in range(0, len(ticks), width):
        times = ticks[start:start+width]
        found = {}
        for component in _VIEWS:
            base = _patch(source, times, radius, component)
            for whiten, data in enumerate((base, _whiten(base, rate))):
                for index, (evidence, views) in enumerate(models):
                    stamps = evidence["anchors"]
                    waves = views[component][whiten]
                    for i, record in _agreement(data, waves, stamps, rate, base):
                        found.setdefault((start+i, index), []).append(dict(
                            component=component, whitened=bool(whiten), **record))
        for (i, model), checks in sorted(found.items()):
            # Views use the same recording. Their agreement is a consistency
            # test, never a set of independent votes for a drum onset.
            if (len({q["component"] for q in checks}) < 2 or
                    not any(q["strong"] for q in checks) or
                    not any(q["present"] for q in checks)):
                continue
            lags = [lag for q in checks for lag in q["lags"]]
            if (max(lags)-min(lags))*1_000_000 > 250*rate:
                continue
            estimate = int(round(float(np.median([q["lags"][0] for q in checks]))))
            # Verify the original PCM inside the agreed position. A clipped
            # patch can create clicks at its two edges, even when the centre
            # itself is silent. Neither click should establish a match.
            at = int(ticks[i])+estimate
            inside = max(2, round(.000125*rate))
            pulse = source[at-inside:at+inside+1].astype(float)
            if np.mean(np.diff(pulse, axis=0)**2) < 1.e-10:
                continue
            results.setdefault(i, []).append(dict(model=model, offset=estimate,
                bounds=[min(lags), max(lags)], checks=checks))
    return results


def _outside(source_length, references, rate, meter, omitted):
    anchors = np.asarray(references)
    if (anchors.ndim != 1 or anchors.dtype.kind not in "iu" or not len(anchors)
            or anchors[0] < 0 or np.max(anchors) >= source_length
            or np.any(np.diff(anchors.astype(np.int64)) < .24*rate)):
        raise ValueError("Invalid reference quarters")
    rows = anchors[:len(anchors)//meter*meter].astype(np.int64).reshape(-1, meter)
    margin = round(.10*rate)+1
    keep = (rows[:, 0] >= margin) & (rows[:, -1]+margin < source_length)
    for left, right in omitted:
        if (not all(isinstance(t, Integral) and not isinstance(t, bool) for t in (left, right))
                or not 0 <= left < right <= source_length):
            raise ValueError("Invalid excluded sample range")
        keep &= (rows[:, -1]+margin < left) | (rows[:, 0]-margin >= right)
    valid = rows[keep]
    cap = min(144, max(32, round(144*48000/rate)))
    if len(valid) > cap:
        valid = valid[np.linspace(0, len(valid)-1, cap, dtype=int)]
    return valid.ravel()


def recurring_texture(source, guides, reference_quarters, rate, *, beats_per_bar,
                      exclude=(), component="side", origin=0, step=5, verify=False):
    """Fit references elsewhere in the recording, then measure every test slot.

    Supply four positions per test quarter and one position per reference
    quarter. The first reference quarter must start a bar. All input samples
    are relative to the stereo array. The complete test interval including
    margins is excluded, even when it occurs in the reference array.
    Extra half-open ranges can reserve other test passages. The additional
    origin is for reporting absolute source frames only.
    Set verify=True for the additional direction and perturbation tests.
    Only stable observations are included in cells in that mode.
    """
    if (not all(isinstance(val, Integral) and not isinstance(val, bool)
                for val in (beats_per_bar, origin, step))
            or beats_per_bar not in (3, 4) or step < 1 or origin < 0
            or component not in _VIEWS or type(verify) is not bool):
        raise ValueError("Invalid reference options")
    ticks = _check_inputs(source, guides, rate, fast=True)
    meter, rate, origin = map(int, (beats_per_bar, rate, origin))
    radius = round(.10*rate)
    # A probe may borrow a 12 ms segment up to 241 ms from a
    # candidate, itself up to 67 ms from its tick. Reserve the full area.
    margin = round(.325*rate) if verify else radius
    omit = [(max(0, int(ticks[0])-margin-1), min(len(source), int(ticks[-1])+margin))]
    try:
        omit.extend(exclude)
        refs = _outside(len(source), reference_quarters, rate, meter, omit)
    except TypeError as exc:
        raise ValueError("Invalid reference quarters or held-out ranges") from exc
    eligible = np.flatnonzero((ticks > radius) & (ticks+radius <= len(source)))
    models = _prepare(source, refs, rate, meter, component, int(step)) if len(refs) >= 9*meter else []
    groups = []
    for evidence, _ in models:
        groups.append(dict(evidence, seed=origin+evidence["seed"],
                           references=[origin+q for q in evidence["references"]]))
    cells, outside = [], []
    if verify:
        from .pulse_texture_direction import find_repeats as detect
        from .pulse_texture_probes import verify_texture
    else:
        detect = _scan
    for i, events in sorted(detect(source, ticks[eligible], rate, models).items()):
        k = int(eligible[i])
        guide = origin+int(ticks[k])
        for item in events:
            target = cells if _assigned(ticks, k, item["bounds"]) else outside
            target.append(dict(slot=k, guide=guide, frame=guide+item["offset"],
                               corroborating_frames=[guide+p for p in item["bounds"]],
                               model=item["model"], checks=item["checks"]))
            if verify:
                target[-1].update(direction=item["direction"], wide=item["wide"])
    if verify:
        verify_texture(source, ticks, rate, models, cells, origin)
        withheld = [s for s in cells if s["validation"]["status"] != "verified"]
        cells = [s for s in cells if s["validation"]["status"] == "verified"]
        # Adjacent wide windows can see the same point. Keep both
        # sightings as evidence without counting a second observation.
        by_frame = {(s["frame"], s["model"]): s for s in cells+withheld}
        pending = []
        for other in outside:
            match = by_frame.get((other["frame"], other["model"]))
            if match is None:
                pending.append(other)
            else:
                match.setdefault("also_seen", []).append(other["slot"])
        outside = pending
    return dict(cells=cells, unassigned=outside, templates=groups, advisory_only=True,
                component=component, inspected=len(eligible), slots=len(ticks),
                reference_bars=len(refs)//meter, status="texture_phase",
                **(dict(verified_only=True, withheld=withheld) if verify else {}))
