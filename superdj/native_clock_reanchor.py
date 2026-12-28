"""Re-anchor an automatic native grid at independently verified raw attacks."""
from copy import deepcopy
from math import isfinite

from .native_onset_grid import confirmed_record, evidence_binding


def reanchor_verified_clock(records, plan, rejection):
    evidence = rejection.evidence
    identity = evidence.get('failed_track')
    contradictions = (evidence.get('source_timing_evidence') or {}).get('native_contradictions')
    if not evidence.get('stretch_not_started') or not contradictions:
        return None
    record = next((row for row in records if row['id'] == identity), None)
    if not record or record.get('grid_status') != 'model_predicted' or (record.get('grid') or {}).get('human_reviewed'):
        return None
    original = confirmed_record(record)
    if original is None:
        return None
    revision = deepcopy(original)
    rate = revision['source_sample_rate']
    section = (plan.get('sections') or {}).get(identity) or {}
    locked = [section[key] for key in ('start', 'end') if key in section]
    edits = []
    for datum in contradictions:
        beat = datum.get('absolute_source_beat_index')
        if type(beat) is not int or not 0 <= beat < len(revision['observations']):
            return None
        row = revision['observations'][beat]
        old = revision['corrected_beat_samples'][beat]
        hit = row.get('raw_front_sample')
        views = datum.get('tested_visibility') or {}
        prepared = views.get('prepared_absolute_seconds')
        if (type(hit) is not int or hit != datum.get('original_source_reference_sample')
                or row['beat_index'] != beat or not row['source_primary_observed']
                or not isinstance(prepared, (int, float)) or not isfinite(prepared)
                or not all((views.get(key) or {}).get('native_unique') is True for key in
                           ('original_canonical', 'prepared_canonical', 'original_bass', 'prepared_bass'))
                or abs(prepared-hit/rate) > .0005 or not 0 < abs(hit-old)/rate <= .012
                or max(abs(hit-old)/rate, abs(prepared-old/rate)) <= .003
                or any(abs(old/rate-boundary) < 1/rate for boundary in locked)):
            return None
        revision['corrected_beat_samples'][beat] = hit
        revision['corrected_beats_seconds'][beat] = hit/rate
        row.update(grid_sample=hit, raw_front_offset_seconds=0., source_primary_within_3ms=True)
        edits.append({'beat_index': beat, 'original_sample': old, 'observed_source_sample': hit})
    revision['clock_evidence']['verified_local_reanchors'] = edits
    revision['binding_sha256'] = evidence_binding(revision)
    revised = dict(record, native_onset_grid=revision, beats=revision['corrected_beats_seconds'].copy())
    revised['downbeats'] = [revised['beats'][i] for i in revision['downbeat_indices']]
    if confirmed_record(revised) is None:
        return None
    rows = [revised if row['id'] == identity else row for row in records]
    return rows, {'changed_track': identity, 'boundary': 'verified_native_fronts',
                  'edits': edits, 'section_boundaries_preserved': True,
                  'timing_or_pitch_threshold_changed': False}
