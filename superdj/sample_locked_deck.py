"""Translate verified attack neighborhoods without resampling the timed deck."""

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfiltfilt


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


def align_upper_attack(audio, sample_rate, source, target):
    """Move a verified early upper attack while retaining the kick underneath."""
    intro = round(.0015 * sample_rate)
    fade_in = round(.00183 * sample_rate)
    context = round(.125 * sample_rate)
    delay = target - source
    fade_out = min(round(.001375 * sample_rate), delay // 6)
    tail = min(round(.0052 * sample_rate), delay - intro - fade_out)
    begin, end = source - context, target + context
    if tail < round(.00135 * sample_rate) or delay > round(.032 * sample_rate):
        raise ValueError('Upper onset is too close to the kick or outside the local edit window')
    if begin < 0 or end > len(audio):
        raise ValueError('Upper onset lacks intact context in the deck')
    before = audio[begin:end].astype('float64')
    source -= begin
    target -= begin

    start, stop = source - intro - fade_in, source + tail + fade_out
    extraction = np.r_[np.sin(np.linspace(0, np.pi / 2, fade_in)) ** 2,
                        np.ones(intro + tail),
                        np.cos(np.linspace(0, np.pi / 2, fade_out)) ** 2]
    low_filter = butter(8, 320, btype='lowpass', fs=sample_rate, output='sos')
    upper = before - sosfiltfilt(low_filter, before, axis=0)
    attack = upper[start:stop] * extraction[:, None]
    changed = before.copy()
    changed[start:stop] -= attack
    changed[start + delay:stop + delay] += attack
    changed = changed.astype(audio.dtype)
    if np.max(np.abs(changed)) >= 1:
        raise ValueError('Relocated upper onset clips the deck')

    # Confirm the waveform landed at the requested sample in the actual mixed
    # output. The unaffected kick can share the time of this upper component.
    difference = changed.astype('float64') - before
    central = attack[fade_in:fade_in + 2 * intro]
    positions = range(target - 3, target + 4)
    errors = [np.linalg.norm(difference[p - intro:p + intro] - central) for p in positions]
    if positions[int(np.argmin(errors))] != target or min(errors) > np.linalg.norm(central) * 1e-5:
        raise ValueError('The relocated upper waveform missed its target sample')

    def peak_rise(signal, frame):
        patch = signal[frame - round(.0005 * sample_rate):frame + round(.0026 * sample_rate)]
        energy = np.mean(np.diff(patch, axis=0) ** 2, axis=1)
        return float(np.sqrt(np.max(uniform_filter1d(energy, round(.00048 * sample_rate)))))

    original_rise = peak_rise(before, source)
    remaining_rise = peak_rise(changed, source)
    aligned_rise = peak_rise(changed, target)
    if original_rise <= 0 or remaining_rise > .1 * original_rise or aligned_rise < .70 * original_rise:
        raise ValueError('The upper attack is still early or becomes too weak at the target')

    kick = butter(5, (28, 110), btype='bandpass', fs=sample_rate, output='sos')
    low_before, low_after = [sosfiltfilt(kick, signal, axis=0) for signal in (before, changed)]
    first, last = target - round(.010 * sample_rate), target + round(.068 * sample_rate)
    bass = low_before[first:last]
    lags = range(-3, 4)
    fit = [np.linalg.norm(low_after[first + lag:last + lag] - bass) for lag in lags]
    lag = lags[int(np.argmin(fit))]
    if lag != 0 or min(fit) > np.linalg.norm(bass) * .01:
        raise ValueError('Moving the upper attack would alter the underlying kick')

    audio[begin:end] = changed
    return {'verification': 'isolated upper waveform and unchanged low-band timing',
            'kick_shift_frames': lag,
            'source_reduction_db': 20 * np.log10(max(remaining_rise / original_rise, 1e-12)),
            'first_edit_frame': start + begin, 'last_edit_frame': stop + delay + begin}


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
