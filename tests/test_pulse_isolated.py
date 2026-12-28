"""The fallback bound and its downstream, independently compulsory checks."""
from copy import deepcopy

import numpy as np
import pytest
import soundfile as sf

from superdj.kick_grid import validate_overlap_attacks
from superdj.pulse_preflight import before_stretch
from superdj.pulse_isolated import transient_drift
from superdj.timing_safety import SourceWindowFailure


def impulses(tmp_path, rate, name, offsets, *, n=16, trim=22.8):
    period = rate // 2
    data = np.zeros((n * period, 2), np.float32)
    width = round(.0005 * rate)
    for beat, offset in offsets.items():
        # Exactly one full smoothing window. Its only maximum is at the centre.
        left = beat * period + offset - width // 2
        data[left:left+width, 1] = -.25
    path = tmp_path / (name + '.wav')
    sf.write(path, data, rate, subtype='FLOAT')
    controls = [dict(source_frame=i*period, output_frame=i*period) for i in range(n+1)]
    points = [dict(beat=i, source_seconds=i/2+trim, output_seconds=i/2) for i in range(n+1)]
    return path, dict(trim_start_seconds=trim, output_frames=n*period, anchors=controls,
                      input_output_beat_mapping=dict(head=points, tail=[]))


def forecast(path, warp, rate):
    return before_stretch(warp, {'head':len(warp['anchors'])-1},
                          allow_native_attack_preservation=False,
                          source_path=path, sample_rate=rate)['head']


@pytest.mark.parametrize('rate', [44100, 48000, 96000])
def test_frozen_peak_ids_and_missing_samples(tmp_path, rate):
    offsets = {i:7-i for i in range(1, 14)}
    src, warp = impulses(tmp_path, rate, 'src', offsets)
    ref = deepcopy(warp)
    summary = forecast(src, warp, rate)
    assert warp == ref
    assert summary['unknown_beats'] == [14, 15] and summary['isolated_count'] == 13
    assert summary['source_events'] == 13 and not summary['output_measured']
    out, _ = impulses(tmp_path, rate, 'out', {i:2 for i in range(2, 16)})
    audit = transient_drift(src, out, warp, rate)
    assert [p['beat'] for p in audit['measured']] == list(range(2, 14))
    assert [p['beat'] for p in audit['unverified']] == [1, 14, 15]
    for p in audit['measured']:
        assert p['source_frame'] == p['beat']*(rate//2) + offsets[p['beat']]
        assert p['delay_seconds'] == (2-offsets[p['beat']])/rate


@pytest.mark.parametrize('sign', [-1,1])
def test_intersection_inclusive_at_six_ms_and_one_sample_over(tmp_path, sign):
    rate = 48000
    src, warp = impulses(tmp_path, rate, 'src', {i:sign*288 for i in range(1,9)})
    # Subsequent backend compensation must retain the same nominal projection.
    for control in warp['anchors'][1:-1]:
        control['intended_output_frame'] = control['output_frame']
        control['output_frame'] += sign*20
    assert forecast(src, warp, rate)['source_events'] == 8
    out, _ = impulses(tmp_path, rate, 'out', {i:sign*144 for i in range(1,9)})
    audit = transient_drift(src, out, warp, rate)
    assert audit['maximum_measured_drift_seconds'] == .003
    clips = [dict(id=k, warp=dict(post_render_transient_audit=dict(
        final=dict(measured=[dict(p,role=role) for p in audit['measured']]))))
             for k,role in [('a','tail'),('b','head')]]
    edge = {'from':'a','to':'b','beats':16,'tempo_technique':'shared_phase_sync'}
    validate_overlap_attacks(clips,[edge])
    bad, _ = impulses(tmp_path, rate, 'bad', {i:sign*289 for i in range(1,9)})
    assert transient_drift(bad,out,warp,rate)['maximum_measured_drift_seconds'] > .003
    with pytest.raises(SourceWindowFailure) as error:
        forecast(bad, warp, rate)
    report = error.value.evidence
    assert report['isolated_count'] == len(report['disjoint_native_grid_targets']) == 8
    assert report['source_events'] == 0


def test_isolated_fallback_only_and_no_rescue_by_noise(tmp_path):
    rate = 48000
    src, warp = impulses(tmp_path, rate, 'src', {}, n=64)
    sf.write(src, np.full((rate * 32, 2), .35, dtype=np.float32), rate, subtype='FLOAT')
    with pytest.raises(SourceWindowFailure) as failure:
        forecast(src, warp, rate)
    assert failure.value.evidence['minimum_possible_to_pass'] == 16
    assert not transient_drift(src, src, warp, rate)['measured']
    with pytest.raises(ValueError, match='sample rate'):
        forecast(src, warp, 44100)
    assert before_stretch(warp, {'head':64}, source_path=src, sample_rate=rate,
                          allow_native_attack_preservation=True) == {}
    assert before_stretch(warp, {'head':64}, allow_native_attack_preservation=False) == {}
    warp['source_kick_alignment'] = {'head':{'events':[dict(beat=i) for i in range(1,25)]}}
    assert forecast(src, warp, rate)['source_events'] == 24
