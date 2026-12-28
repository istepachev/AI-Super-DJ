"""Track the late bass envelope separately from a kick's leading waveform."""

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import correlate, hilbert

from .native_onset_grid import CLOCK_TOLERANCE_SECONDS, REFERENCE_RATE


_PRE = round(.045 * REFERENCE_RATE)
_POST = round(.070 * REFERENCE_RATE)
_SEARCH = round(.035 * REFERENCE_RATE)
_CONTEXT = round(.100 * REFERENCE_RATE)
_ALTERNATIVE = round(.012 * REFERENCE_RATE)
_MIN_CORRELATION = .90
_MIN_MARGIN = .02


def _envelope(band, first, last):
    start, end = first - _CONTEXT, last + _CONTEXT
    if start < 0 or end > len(band):
        return None
    analytic = hilbert(np.asarray(band[start:end], dtype=np.float64))
    energy = uniform_filter1d(np.abs(analytic) ** 2, size=49)
    return energy[_CONTEXT:-_CONTEXT]


def body_template(band, seconds):
    centre = round(seconds * REFERENCE_RATE)
    return _envelope(band, centre - _PRE, centre + _POST)


def match_body(band, seconds, template):
    """Measure translation of the energy contour, ignoring carrier phase."""
    centre = round(seconds * REFERENCE_RATE)
    energy = _envelope(band, centre - _SEARCH - _PRE, centre + _SEARCH + _POST)
    if energy is None:
        return {'eligible': False, 'reason': 'outside available bass context'}
    reference = np.asarray(template, dtype=np.float64)
    if len(reference) != _PRE + _POST or not np.isfinite(reference).all():
        raise ValueError('Native low-energy reference does not match expected geometry')
    reference = reference - reference.mean()
    width = len(reference)
    cumulative = np.r_[0., np.cumsum(energy)]
    square = np.r_[0., np.cumsum(energy ** 2)]
    variance = square[width:] - square[:-width] - (cumulative[width:] - cumulative[:-width]) ** 2 / width
    scores = correlate(energy, reference, mode='valid') / np.sqrt(np.maximum(variance * (reference @ reference), 1e-30))
    peak = int(np.argmax(scores))
    outside = np.abs(np.arange(len(scores)) - peak) > _ALTERNATIVE
    score = float(np.clip(scores[peak], -1, 1))
    margin = float(scores[peak] - scores[outside].max())
    return {'eligible': bool(2 < peak < len(scores) - 3 and score >= _MIN_CORRELATION and margin >= _MIN_MARGIN),
            'time': (centre + peak - _SEARCH) / REFERENCE_RATE,
            'template_correlation': score, 'alternative_peak_margin': margin}


def retain_original_bodies(bass, observations, sample_rate):
    """Bind only observed body maxima lying beyond the front-centred template."""
    bodies = {}
    for event in observations:
        body = event.get('low_body_sample')
        front = event['raw_front_sample']
        if body is None or not event.get('low_eligible') or not .045 < (body - front) / sample_rate <= .155:
            continue
        seconds = body / sample_rate
        reference = body_template(bass, seconds)
        if reference is None:
            continue
        matched = match_body(bass, seconds, reference)
        if matched['eligible'] and abs(matched['time'] - seconds) <= CLOCK_TOLERANCE_SECONDS:
            bodies[event['beat_index']] = (body, reference.astype('float32'))
    return bodies


def retain_prepared_bodies(bass, warp, events, originals, source_rate, sample_rate):
    from .sync import project_source_frame

    trim = warp['trim_start_seconds']
    source_controls = [anchor['source_frame'] for anchor in warp['anchors']]
    output_controls = [anchor.get('intended_output_frame', anchor['output_frame']) for anchor in warp['anchors']]
    observations, templates = [], []
    for event in events:
        original = originals.get(event['absolute_source_beat_index'])
        if original is None:
            continue
        body, reference = original
        centre = body / source_rate - trim
        matched = match_body(bass, centre, reference)
        if not matched['eligible'] or abs(matched['time'] - centre) > CLOCK_TOLERANCE_SECONDS:
            continue
        frame = round(matched['time'] * sample_rate)
        front = event['prepared_clip_native_sample']
        if not front < frame <= source_controls[-1]:
            continue
        offset = (project_source_frame(frame, source_controls, output_controls)
                  - project_source_frame(front, source_controls, output_controls))
        target = round(event['output_seconds'] * sample_rate) + round(offset)
        observations.append({'beat': event['beat'], 'source_body_sample': body,
                             'prepared_body_sample': frame, 'expected_body_frame': target,
                             'source_prepared_correlation': matched['template_correlation']})
        templates.append(body_template(bass, matched['time']))
    return observations, np.asarray(templates, dtype='float32')


def audit_body_landmarks(audio, sample_rate, section_start_frame, contract):
    from .kick_grid import attack_band

    if not contract:
        return []
    with np.load(contract['native_body_landmark_templates_path'], allow_pickle=False) as archive:
        templates = archive['templates']
    events = contract['events']
    if templates.shape != (len(events), _PRE + _POST):
        raise ValueError('Late body references do not match bound source events')
    bass = attack_band(audio, sample_rate, (35, 180))
    result = []
    for event, template in zip(events, templates):
        target = event['expected_body_frame']
        row = match_body(bass, (target - section_start_frame) / sample_rate, template)
        local_time = row.pop('time', None)
        observed = section_start_frame + round(local_time * sample_rate) if row['eligible'] else None
        if observed is None:
            row.setdefault('reason', 'same original bass envelope is weak or ambiguous in timed PCM')
        result.append({**event, **row, 'observed_body_frame': observed,
                       'delay_seconds': (observed - target) / sample_rate if observed is not None else None})
    return result
