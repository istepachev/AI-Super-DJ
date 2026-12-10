"""Localize an independently recognized leading front on the PCM clock."""

import numpy as np
from scipy.signal import butter, correlate, sosfilt

from .native_onset_grid import (CLOCK_TOLERANCE_SECONDS, REFERENCE_BAND, REFERENCE_RATE,
                               _mono, causal_raw_front)


def _causal_window(audio, sos, first, last, preroll):
    start = max(0, first - preroll)
    return sosfilt(sos, _mono(audio[start:last]))[first - start:]


def retain_sample_fronts(audio, sample_rate, centres, eligible):
    """Keep the physical rise in the prepared waveform, before stretching."""
    half = round(.012 * sample_rate)
    preroll = round(.050 * sample_rate)
    raw_context = round(.072 * sample_rate)
    radius = round(CLOCK_TOLERANCE_SECONDS * sample_rate)
    sos = butter(3, REFERENCE_BAND, 'bandpass', fs=sample_rate, output='sos')
    templates = np.zeros((len(centres), 2 * half), dtype='float32')
    frames = [None] * len(centres)
    offsets = [None] * len(centres)
    for i in eligible:
        centre = round(centres[i] * sample_rate)
        start = centre - raw_context
        end = centre + raw_context
        if start < 0 or end > len(audio):
            continue
        raw = causal_raw_front(_mono(audio[start:end]), sample_rate, (centre - start) / sample_rate)
        if not raw or raw['raw_onset_sample'] is None:
            continue
        frame = start + raw['raw_onset_sample']
        # An alternative click must not replace the independently found event.
        if abs(frame - centre) > radius:
            continue
        templates[i] = _causal_window(audio, sos, frame - half, frame + half, preroll)
        frames[i] = frame
        detector_frame = round(round(centres[i] * REFERENCE_RATE) * sample_rate / REFERENCE_RATE)
        offsets[i] = frame - detector_frame
    return templates, frames, offsets


def localize_sample_fronts(audio, sample_rate, coarse_rows, templates, source_frames, source_offsets):
    """Search actual output samples near an eligible short-template match.

    The 8 kHz short/full identity checks still own event selection. A local
    match can refine its timestamp but cannot supply a missing identity.
    """
    half = round(.012 * sample_rate)
    radius = round(.001 * sample_rate)
    preroll = round(.050 * sample_rate)
    if (templates.shape != (len(coarse_rows), 2 * half)
            or len(source_frames) != len(coarse_rows) or len(source_offsets) != len(coarse_rows)):
        raise ValueError('Native PCM front references no longer match their source events')
    sos = butter(3, REFERENCE_BAND, 'bandpass', fs=sample_rate, output='sos')
    result = [None] * len(coarse_rows)
    for i, (row, template, source_frame, offset) in enumerate(zip(coarse_rows, templates, source_frames, source_offsets)):
        if not row['eligible'] or source_frame is None:
            continue
        centre = round(row['time'] * sample_rate) + offset
        first = centre - radius - half
        last = centre + radius + half
        if first < 0 or last > len(audio):
            continue
        segment = _causal_window(audio, sos, first, last, preroll)
        reference = template.astype('float64')
        cross = correlate(segment, reference, mode='valid', method='direct')
        energy = np.r_[0., np.cumsum(segment * segment)]
        power = energy[len(reference):] - energy[:-len(reference)]
        scores = cross / np.sqrt(np.maximum(power * (reference @ reference), 1e-30))
        maximum = int(np.argmax(scores))
        if (maximum == 0 or maximum == len(scores) - 1 or scores[maximum] < .90
                or np.count_nonzero(scores >= scores[maximum] - 1e-10) != 1):
            continue
        result[i] = {'observed_pcm_frame': centre + maximum - radius,
                     'prepared_pcm_front_frame': source_frame,
                     'pcm_front_correlation': float(np.clip(scores[maximum], -1, 1))}
    return result
