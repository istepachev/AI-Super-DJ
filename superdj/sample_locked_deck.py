"""Translate verified attack neighborhoods without resampling the timed deck."""

import numpy as np
from scipy.ndimage import uniform_filter1d


def locate_preserved_attack(audio, reference, expected_frame, radius):
    """Find one exact stereo excerpt near its expected location in output PCM."""
    half = len(reference) // 2
    if not half or not np.any(reference) or radius < 0:
        return None
    first = max(0, expected_frame - radius - half)
    end = min(len(audio), expected_frame + radius + len(reference) - half)
    # Find candidate starts from one channel, then verify every sample of both.
    span = audio[first:end]
    pivot, channel = np.unravel_index(np.abs(reference).argmax(), reference.shape)
    positions = np.flatnonzero(span[:, channel] == reference[pivot, channel]) - pivot
    matches = [first + int(pos) + half for pos in positions if 0 <= pos <= len(span) - len(reference)
               and np.array_equal(span[pos:pos + len(reference)], reference)]
    return matches[0] if len(matches) == 1 else None


def lock_attack_samples(audio, sample_rate, anchors, *, maximum_shift_seconds=.012):
    """Place each (observed, target) front on the target sample of the same deck.

    Around an anchor, every channel is an exact integer translation of the
    original rendered PCM. Between anchors the two translations are joined in
    a low-difference, low-energy part of the waveform. The clip endpoints,
    duration and regions outside the corrected span retain their sample clock.
    """
    if audio.ndim != 2 or not np.isfinite(audio).all() or sample_rate < 8000:
        raise ValueError('Sample locking needs finite sample-by-channel PCM')
    anchors = sorted(anchors, key=lambda anchor: anchor[1])
    if not anchors:
        return audio.copy(), []
    max_half_join = round(.006 * sample_rate)
    max_protection = round(.040 * sample_rate)
    min_gap = round(.006 * sample_rate)
    max_shift = round(maximum_shift_seconds * sample_rate)
    if any(type(observed) is not int or type(target) is not int or abs(observed - target) > max_shift
           for observed, target in anchors):
        raise ValueError('Invalid or unsafe integer attack correction')
    controls = [(0, 0), *anchors, (len(audio) - 1, len(audio) - 1)]
    gaps = [min(b_obs - a_obs, b_target - a_target)
            for (a_obs, a_target), (b_obs, b_target) in zip(controls, controls[1:])]
    if min(gaps) < min_gap:
        raise ValueError('Distinct, ordered attack fronts are required for an independent join')
    half_joins = [min(max_half_join, gap // 6) for gap in gaps]
    protection = [min(max_protection, gap // 2 - half_join)
                  for gap, half_join in zip(gaps, half_joins)]

    result = np.empty_like(audio)
    cursor = 0
    joins = []
    for (left_obs, left), (right_obs, right), half_join, guard in zip(
            controls, controls[1:], half_joins, protection):
        a = left_obs - left
        b = right_obs - right
        if a == b:
            continue
        midpoint = (left + right) // 2
        start = max(left + guard + half_join, midpoint - round(.075 * sample_rate))
        stop = min(right - guard - half_join, midpoint + round(.075 * sample_rate))
        start = max(start, half_join - min(a, b))
        stop = min(stop, len(audio) - half_join - max(a, b))
        if start > stop:
            raise ValueError('An attack correction would read outside the deck')
        search_start, search_end = start - half_join, stop + half_join
        first = audio[search_start + a:search_end + a].astype('float64')
        second = audio[search_start + b:search_end + b].astype('float64')
        power = np.mean((first - second) ** 2 + .03 * (first ** 2 + second ** 2), axis=1)
        cost = uniform_filter1d(power, size=2 * half_join)
        centre = start + int(np.argmin(cost[half_join:half_join + stop - start + 1]))
        cut = centre - half_join
        end = centre + half_join
        ramp = (1 - np.cos(np.linspace(0, np.pi, 2 * half_join, dtype=np.float64))) / 2
        result[cursor:cut] = audio[cursor + a:cut + a]
        result[cut:end] = audio[cut + a:end + a] * (1 - ramp[:, None]) + audio[cut + b:end + b] * ramp[:, None]
        joins.append({'start_frame': cut, 'end_frame': end, 'left_offset_frames': a, 'right_offset_frames': b})
        cursor = end
    result[cursor:] = audio[cursor:]
    # Check the result using the physical PCM at each transported onset.
    for (observed, target), before, after in zip(anchors, protection, protection[1:]):
        if not np.array_equal(result[target - before:target + after],
                              audio[observed - before:observed + after]):
            raise RuntimeError('A crossfade touched a protected attack neighborhood')
    return result, joins
