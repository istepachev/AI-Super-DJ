"""Independent stereo measurements on all four divisions of every review beat."""

import numpy as np
from scipy.signal import butter, sosfiltfilt, find_peaks

from .djstudio_review import _bass_rise, _landmark
from .review_layers import review_layers, _rises
from .sample_locked_deck import lock_attack_samples, locate_preserved_attack
from .source_deck_fronts import _match, _change


def sixteenths(quarters):
    """Interpolate the exported beat map, rounding absolute positions only."""
    q = np.asarray(quarters)
    if (q.ndim != 1 or len(q) < 2 or q.dtype.kind not in "iu" or q[0] < 0
            or np.any(q[1:] <= q[:-1])):
        raise ValueError("Expected increasing quarter positions")
    frames = np.rint(np.interp(np.arange(4*len(q)-3), 4*np.arange(len(q)), q)).astype(int)
    if np.any(np.diff(frames) <= 0):
        raise ValueError("Collapsed subdivision")
    return frames


def _edges(patch, rate, reach, body):
    """Candidate change points with local contrast at two or more scales."""
    mid = len(patch)//2
    cs = np.r_[0., np.cumsum(np.mean(patch**2, axis=1))]
    positions = np.arange(mid-reach, mid+reach+1)
    ms = rate / 1000
    votes = []
    for ms_width in ((2.8, 4., 5.5) if body else (.9, 1.65, 2.4)):
        w = round(ms_width*ms)
        post = (cs[positions+w]-cs[positions])/w
        pre = (cs[positions]-cs[positions-2*w])/(2*w)
        floor = max(1.e-10, post.max()*.009)
        contrast = (post+floor)/(pre+floor)
        peaks = find_peaks(contrast, distance=round(2.8*ms), height=4.)[0]
        for i in peaks:
            if post[i] < max(1.e-8, floor*9):
                continue
            frame = positions[i]
            span = np.arange(frame-w//2, frame+w//2+1)
            level = (post[i]-pre[i])/np.log(contrast[i])-floor
            at = int(span[np.argmin(cs[span]-level*span)])
            if abs(at-mid) < reach:
                votes.append((at, w, float(contrast[i]), float(post[i])))
    candidates = []
    tol = round(ms*(.65 if body else .35))
    for at, _, _, _ in votes:
        group = [r for r in votes if abs(r[0]-at) <= tol]
        if len({r[1] for r in group}) < 2:
            continue
        point = int(round(np.median([r[0] for r in group])))
        if all(abs(point-r[0]) > tol for r in candidates):
            candidates.append((point, float(np.median([r[2] for r in group])),
                               float(np.median([r[3] for r in group]))))
    return candidates


def _identity(src, dst, event, reach, rate, body):
    """Find the same stereo waveform in either direction, rejecting cycle slips."""
    mid = len(src)//2
    ms = rate/1000
    pre = round(1.2*ms)
    results = []
    for width in ((7., 13.) if body else (3.5, 7.)):
        end = round(width*ms)
        ref = src[event-pre:event+end]
        span = dst[mid-reach-pre:mid+reach+end]
        pos, best, second = _match(span, ref, round((2.4 if body else .6)*ms))
        if (pos in (0, 2*reach) or best < (.90 if body else .78)
                or best-second < (.065 if body else .11)):
            return None
        results.append((pos+mid-reach, best))
    if abs(results[0][0]-results[1][0]) > max(2, round((.22 if body else .09)*ms)):
        return None
    return results[0][0], min(r[1] for r in results)


def _corroborate(src, dst, rate, reach, band):
    body = band == "mid"
    middle = len(src)//2
    a = _edges(src, rate, reach, body)
    b = _edges(dst, rate, reach, body)
    if not a or not b:
        return [], bool(a), bool(b)
    result = []
    tol = round((.0007 if body else .0004)*rate)
    for pos, rise, power in b:
        fit = _identity(dst, src, pos, reach, rate, body)
        if fit is None:
            continue
        compatible = [r for r in a if abs(r[0]-fit[0]) <= tol]
        if len(compatible) != 1:
            continue
        native, contrast, _ = compatible[0]
        back = _identity(src, dst, native, reach, rate, body)
        if back is None or abs(back[0]-pos) > tol:
            continue
        result.append(dict(method=band, offset=pos-middle, native_offset=native-middle,
                           correlation=min(fit[1], back[1]), rise_db=float(10*np.log10(min(rise, contrast))),
                           power_db=float(10*np.log10(power))))
    return result, True, True


def _masked(original, output, rate, reach):
    """A sharp source edge can be smeared in the time-stretched deck.

    Require an unambiguous round trip and local growth in the quieter copy.
    A match to a steady note alone does not establish an onset.
    """
    a, b = _change(original), _change(output)
    middle = len(a)//2
    hits = []
    for shift, _, _ in _rises(a, rate, reach):
        pos = middle + shift
        fwd = _identity(a, b, pos, reach, rate, False)
        if fwd is None or fwd[1] < .88:
            continue
        back = _identity(b, a, fwd[0], reach, rate, False)
        if back is None or back[1] < .88 or abs(back[0]-pos) > 2:
            continue
        levels, rises = [], []
        for y, k in ((a, pos), (b, fwd[0])):
            for scale in (.0016, .003):
                w = round(rate*scale)
                post = np.mean(y[k:k+w]**2)
                prev = np.mean(y[k-2*w:k]**2)
                levels.append(post)
                rises.append(post/(prev+1.e-10))
        if min(rises) >= 3.1 and min(levels) >= 2.e-7:
            hits.append(dict(method="masked", native_offset=shift, offset=fwd[0]-middle,
                             correlation=min(back[1], fwd[1]), rise_db=float(10*np.log10(min(rises))),
                             power_db=float(10*np.log10(min(levels)))))
    return hits


def _early_rise(x, rate):
    """Resolve a quiet first step before a second louder bass cycle."""
    votes = []
    # Retain the same first step when the loud second step enters the
    # centre of the search after translating the previously measured hit.
    for ms in range(-19, 8):
        shift = round(ms*rate/1000)
        edge = _landmark(x, rate, True, len(x)//2+shift)
        if edge and edge["spread"] <= .0008*rate:
            votes.append(shift+edge["offset"])
    for start in sorted(votes):
        group = [i for i in votes if start <= i <= start+.0005*rate]
        if len(group) >= 4 and abs(start) < .016*rate:
            return dict(offset=int(round(np.median(group))), spread=max(group)-min(group),
                        windows=len(group))


def _sweep(x, rate):
    """Look for a sustained low rise followed by a falling pitch, not a step alone."""
    mark = _bass_rise(x, rate)
    if mark is None or mark["offset"] > .015*rate:
        early = _early_rise(x, rate)
        if early is not None and (mark is None or early["offset"] < mark["offset"]-.005*rate):
            mark = early
    if not mark or mark["spread"] > .00085*rate:
        return None
    k = len(x)//2+mark["offset"]
    tail = x[k:k+round(.055*rate)].mean(axis=1)
    bg = x[k-round(.041*rate):k-round(.015*rate)]
    rms2 = float(np.mean(tail**2))
    ratio = rms2/(np.mean(bg**2)+1.e-10)
    if rms2 < 1.e-6 or ratio < 3.2:
        return None
    crossings = np.flatnonzero(np.diff(np.signbit(tail)))
    seconds = (crossings[1:]+crossings[:-1])/(2*rate)
    freq = (.5*rate)/np.diff(crossings)
    early, late = freq[seconds < .019], freq[seconds > .031]
    if min(len(early), len(late)) < 2:
        return None
    high, low = float(np.median(early)), float(np.median(late))
    if not (42 < low < 135 and low*1.24 < high < 255):
        # A second instrument can add zero crossings. Require a descending
        # spectral ridge before accepting this alternative measurement.
        h = round(.010*rate)
        n = round(.20*rate)
        if k+round(.055*rate)+h > len(x):
            return None
        curve = []
        for ms in (5, 15, 25, 35, 45, 55):
            p = k+round(ms*.001*rate)
            wave = x[p-h:p+h].mean(axis=1)*np.hanning(2*h)
            bins = np.abs(np.fft.rfft(wave, n))
            curve.append((int(np.argmax(bins[8:50]))+8)*rate/n)
        high, low = float(np.median(curve[:3])), float(np.median(curve[3:]))
        if (not 45 < low < 125 or high < 1.25*low or high > 210
                or np.corrcoef(np.arange(6), curve)[0, 1] > -.78):
            return None
        mark = dict(mark, ridge=curve)
    return dict(mark, early=high, late=low, rise_db=float(10*np.log10(ratio)),
                power_db=float(10*np.log10(rms2)))


def low_pulses(source, deck, rows, rate):
    """Independent, softer landmarks. Never report them as sharp attacks.

    Require matching pitch evolution in both copies and a repeated waveform
    in at least three OTHER source bars. Do not use a grid point as an onset.
    """
    radius = round(.090*rate)
    sos = butter(3, (48, 300), btype="bandpass", fs=rate, output="sos")
    candidates = {}
    for row in rows:
        a, b = row["native"], row["target"]
        if min(a, b, len(source)-a, len(deck)-b) < radius:
            continue
        src = sosfiltfilt(sos, source[a-radius:a+radius], axis=0)
        left = _sweep(src, rate)
        if left is None:
            continue
        right = _sweep(sosfiltfilt(sos, deck[b-radius:b+radius], axis=0), rate)
        if right is None or any(abs(np.log(left[f]/right[f])) > .35 for f in ("early", "late")):
            continue
        candidates[row["slot"]] = left, right, src.mean(axis=1)[::4, None]
    result = {}
    half, width = round(.014*rate/4), round(.045*rate/4)
    for i, (left, right, signal) in candidates.items():
        k = (radius+left["offset"])//4
        wave = signal[k:k+width]
        votes = {}
        for j, (peer, _, other) in candidates.items():
            if i//16 == j//16 or i%4 != j%4:
                continue
            u = (radius+peer["offset"])//4
            lag, score, second = _match(other[u-half:u+width+half], wave, round(.003*rate/4))
            if 0 < lag < 2*half and score > .78 and score-second > .08:
                votes[j//16] = max(score, votes.get(j//16, 0.))
        if len(votes) >= 3:
            result[i] = dict(method="low_pulse", native_offset=left["offset"], offset=right["offset"],
                             source=left, output=right, supporting_bars=len(votes),
                             peer_correlation=float(np.median(list(votes.values()))))
    return result


def _choose(events, rate):
    """Select one leading sound. Preserve flams and rolls as separate observations."""
    if not events:
        return None
    def quality(r):
        return (min(18., r["rise_db"]) + 20*r["correlation"]
                + .35*max(-40., r["power_db"]) + (3 if r["method"] == "stereo" else 0))
    best = max(events, key=quality)
    # Prefer a proven leading edge of a close double hit to its louder tail.
    first = min((r for r in events if 0 <= best["offset"]-r["offset"] <= .012*rate
                 and quality(r) >= quality(best)-5), key=lambda r: r["offset"])
    if first["method"] == "mid":
        # The click can precede the rise in the body of the same drum.
        return min((r for r in events if r["method"] == "stereo" and r["correlation"] >= .9
                    and 0 <= first["offset"]-r["offset"] <= .0015*rate),
                   key=lambda r: r["offset"], default=first)
    return first


def measure_cells(source, deck, native, frames, rate):
    """Measure every cell directly. No neighbouring beat or global BPM is required."""
    native, frames = np.asarray(native), np.asarray(frames)
    if (rate < 16000 or native.shape != frames.shape or frames.ndim != 1
            or len(frames) < 5 or (len(frames)-1)%4):
        raise ValueError("Expected two sixteenth-note clocks including the final boundary")
    for x, ticks in ((source, native), (deck, frames)):
        if (x.ndim != 2 or x.shape[1] != 2 or ticks.dtype.kind not in 'iu'
                or ticks[0] < 0 or ticks[-1] > len(x) or np.any(ticks[1:] <= ticks[:-1])
                or not np.isfinite(x).all()):
            raise ValueError("Invalid stereo PCM or clock")
    radius = round(.056*rate)
    reach = min(round(.037*rate), int(min(np.diff(native).min(), np.diff(frames).min())*.32))
    if reach < .012*rate:
        raise ValueError("Subdivision is too short to separate attacks")
    bands = {"high": (2000, min(15500, .45*rate)), "mid": (180, 1450)}
    filters = {k: butter(3, v, btype="bandpass", fs=rate, output="sos") for k, v in bands.items()}
    side = [butter(3, (lo, min(hi, .45*rate)), btype="bandpass", fs=rate, output="sos")
            for lo, hi in ((4200, 15200), (1400, 4400), (700, 8000), (230, 1500))]
    rows = []
    for i, (s, t) in enumerate(zip(native[:-1], frames[:-1])):
        s, t = int(s), int(t)
        row = dict(slot=i, native=s, target=t, events=[], status="boundary", chosen=None)
        rows.append(row)
        if min(s, len(source)-s, t, len(deck)-t) < radius:
            continue
        candidates = row["events"]
        for r in review_layers(source, deck, s, t, rate):
            if abs(r["offset"]) <= reach and abs(r["native_offset"]) <= reach:
                candidates.append(dict(r, method="stereo"))
        if not candidates:
            candidates.extend(_masked(source[s-radius:s+radius], deck[t-radius:t+radius], rate, reach))
        row.update(native_rise=bool(candidates), output_rise=bool(candidates))
        for band, sos in filters.items():
            src = sosfiltfilt(sos, source[s-radius:s+radius], axis=0)
            dst = sosfiltfilt(sos, deck[t-radius:t+radius], axis=0)
            hits, left, right = _corroborate(src, dst, rate, reach, band)
            row["native_rise"] |= left
            row["output_rise"] |= right
            candidates.extend(hits)
        good = [r for r in candidates if r["correlation"] >= .70 and r["power_db"] >= -68
                and r["rise_db"] >= 4.9]
        if not good:
            # A centred bass or voice can hide a panned percussion part.
            for j, sos in enumerate(side):
                src = sosfiltfilt(sos, np.diff(source[s-radius:s+radius].astype(float), axis=1), axis=0)
                dst = sosfiltfilt(sos, np.diff(deck[t-radius:t+radius].astype(float), axis=1), axis=0)
                hits, left, right = _corroborate(src, dst, rate, reach, "mid" if j == 3 else "high")
                row["native_rise"] |= left
                row["output_rise"] |= right
                for hit in hits:
                    hit.update(method="side", filter_index=j)
                    candidates.append(hit)
                    if hit["power_db"] > -68 and hit["correlation"] >= .91 and hit["rise_db"] >= 7:
                        good.append(hit)
        row["chosen"] = _choose(good, rate)
        row["status"] = ("observed" if good else "weak" if candidates else
                         "ambiguous" if row["native_rise"] and row["output_rise"] else
                         "source_only" if row["native_rise"] else
                         "render_only" if row["output_rise"] else "no_rise")
    return rows


def select_fronts(rows, pulses, rate, *, quarters, grid, eighths, protected_low=()):
    """Choose one time reference per cell for a separately quantized review.

    Retain the previous source identity for primary beats and straight eighths.
    Convert previous *absolute* positions to the actual exported clock first.
    Additional strokes in a roll stay on the record; never collapse them.
    """
    if len(rows) != 4*len(quarters) or len(quarters) != len(eighths):
        raise ValueError("Inconsistent reference lengths")
    result = []
    for slot, row in enumerate(rows):
        i, phase = divmod(slot, 4)
        if row["slot"] != slot or quarters[i]["target"] != rows[4*i]["target"]:
            raise ValueError("Inconsistent reference clock")
        prior = quarters[i] if not phase else eighths[i] if phase == 2 else None
        fallback = grid.get(slot)
        front = row["chosen"]
        if phase == 2 and fallback and fallback["offset"] is not None:
            prior = fallback
        if (prior is None or prior["offset"] is None) and front is None:
            prior = fallback
        if prior is not None and prior["offset"] is not None:
            if abs(prior["target"]-row["target"]) > .003*rate:
                raise ValueError("Stale subdivision reference")
            front = dict(method=prior["method"], offset=int(prior["target"]+prior["offset"]-row["target"]),
                         native_offset=int(prior["source_front"]-row["native"]), previous=True)
        pulse = pulses.get(slot)
        if front is None or (not phase and i in protected_low and quarters[i]["offset"] is None):
            front = pulse
        result.append(dict(row, anchor=front, pulse=pulse))
    return result


def check_transport(original, exported, rows, rate):
    """Locate each measured stereo excerpt in the decoded result, including guards."""
    if (original.shape != exported.shape or original.dtype != exported.dtype
            or not np.isfinite(exported).all() or np.max(np.abs(exported)) >= 1):
        raise ValueError("Unsafe exported deck")
    guard = round(.009*rate)
    findings = {}
    for row in rows:
        k, event = row["target"], row["anchor"]
        if k == 0 and event is None:
            if not np.array_equal(original[:guard], exported[:guard]):
                raise ValueError("Changed unmeasured clip start")
            continue
        off = int(event["offset"]) if event else 0
        ref = original[k+off-guard:k+off+guard]
        if len(ref) != 2*guard or not np.array_equal(exported[k-guard:k+guard], ref):
            raise ValueError(f"Unpreserved cell {row['slot']}")
        if event:
            match = locate_preserved_attack(exported, ref, k, round(.075*rate))
            if match != k:
                raise ValueError(f"Missing or duplicated attack in cell {row['slot']}")
            findings[row["slot"]] = match-k
    return findings


def _roll_guards(deck, result, rows, rate):
    """Keep the internal timing of additional strokes, even near a join."""
    guard = round(.003*rate)
    for row in rows:
        shift = int(row["anchor"]["offset"]) if row["anchor"] else 0
        for event in row["events"]:
            origin = row["target"] + int(event["offset"])
            goal = origin-shift
            # A return join can repeat a stationary neighbour even when its
            # entire original excerpt is still present at the expected time.
            ref = deck[origin-guard:origin+guard]
            if locate_preserved_attack(result, ref, goal, round(.075*rate)) != goal:
                yield origin, goal


def quantize_copy(deck, rows, end, rate):
    """Explicit all-subdivision alternative. Unobserved positions are guards only."""
    anchors = []
    if not rows or not rows[-1]["target"] < end <= len(deck):
        raise ValueError("Invalid end boundary")
    start = rows[0]["target"]
    if start > .12*rate:
        guard = start-round(.11*rate)
        anchors.append((guard, guard))
    for i, row in enumerate(rows):
        k, anchor = row["target"], row["anchor"]
        if (row["slot"] != i or k < 0 or (i and k-rows[i-1]["target"] < .10*rate)
                or (anchor and (k < .05*rate or "native_offset" not in anchor))):
            raise ValueError("Unsafe review clock or unsupported anchor")
        if k:
            anchors.append((k+int(anchor["offset"]) if anchor else k, k))
    if end < len(deck)-round(.01*rate):
        anchors.append((int(end), int(end)))
    for attempt in range(4):
        y, joins = lock_attack_samples(deck, rate, anchors, maximum_shift_seconds=.037)
        missed = sorted(_roll_guards(deck, y, rows, rate))
        if not missed:
            break
        # Add only missing guards. Always retry from the unedited stereo,
        # so repeated adjustments never accumulate extra crossfades.
        for origin, goal in missed:
            if all(min(abs(origin-a), abs(goal-b)) > .010*rate for a, b in anchors):
                anchors.append((origin, goal))
    else:
        raise ValueError("Neighbouring strokes cannot safely share a time change")
    if (not np.array_equal(deck[:max(0, start-round(.11*rate))], y[:max(0, start-round(.11*rate))])
            or not np.array_equal(deck[end:], y[end:])):
        raise ValueError("Changed protected context")
    check_transport(deck, y, rows, rate)
    return y, joins


def straightened_review(source, deck, native_ticks, beat_frames, rate, previous, *, protected_low=()):
    """Build a new straightened stereo deck from a prior review and its clocks.

    Pass the source time map at sixteenth resolution and local DJ.Studio
    quarter positions, both including the end boundary. No global tempo
    estimate or user-interface time rounding enters the exported clock.
    For a two-deck project call once per lane, then run check_transport
    again on each embedded stream after packaging.
    """
    ticks = sixteenths(beat_frames)
    measured = measure_cells(source, deck, native_ticks, ticks, rate)
    pulses = low_pulses(source, deck, measured, rate)
    selected = select_fronts(measured, pulses, rate, quarters=previous["quarters"],
                             grid={int(k): v for k, v in previous["grid"].items()},
                             eighths=previous["eighths"], protected_low=protected_low)
    audio, joins = quantize_copy(deck, selected, int(ticks[-1]), rate)
    return audio, selected, joins
