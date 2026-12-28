"""An isolated stereo transient and an independent physical readback."""
from copy import deepcopy

import numpy as np
import pytest
import soundfile as sf

from superdj.kick_grid import validate_overlap_attacks
from superdj.verified_integer_timing import _proposals, tighten_deck


def probe(tmp_path, role, rate, residual):
    target = rate//2
    data = np.random.default_rng(42).normal(0, .003, (rate, 2)).astype('<f4')
    data[target+residual] = [.4, -.29]
    deck, voice = [tmp_path / (role+name+'.wav') for name in ('-deck', '-voice')]
    sf.write(deck, data, rate, subtype='FLOAT')
    sf.write(voice, data*.25, rate, subtype='FLOAT')

    def measure(path, warp, rate):
        current = sf.read(path, dtype='float32', always_2d=True)[0]
        observed = int(np.abs(current[:, 0]).argmax())
        point = dict(role=role, beat=1, expected_seconds=target/rate, grid_output_seconds=target/rate,
                     observed_seconds=observed/rate, delay_seconds=(observed-target)/rate)
        return dict(measured=[dict(point, view='primary'), dict(point, view='pcm_initial_front',
                    expected_output_frame=target, observed_output_frame=observed)],
                    maximum_measured_drift_seconds=abs(observed-target)/rate, all_interior_beats_verified=True)

    warp = {'source_kick_alignment': {role: {'events': [{'beat': 1}]}},
            'post_render_transient_audit': {'final': measure(deck, None, rate)}}
    return dict(id=role, audio_path=str(deck), aligned_vocal_path=str(voice), warp=warp, output_frames=rate), measure, data


@pytest.mark.parametrize('rate', [44100, 48000])
def test_two_individually_legal_decks_can_disagree(tmp_path, rate):
    clips, runs = [], []
    for role, seconds in [('tail', -.001291667), ('head', .001958333)]:
        clip, measure, data = probe(tmp_path, role, rate, round(seconds*rate))
        clips.append(clip)
        runs.append((clip, measure, data))
    edge = dict(tempo_technique='shared_phase_sync', beats=2, to='head')
    edge['from'] = 'tail'
    with pytest.raises(ValueError, match='rendered attacks differ'):
        validate_overlap_attacks(clips, [edge])
    for clip, measure, data in runs:
        tighten_deck(clip, rate, measure)
        actual = sf.read(clip['audio_path'], dtype='float32')[0]
        voice = sf.read(clip['aligned_vocal_path'], dtype='float32')[0]
        np.testing.assert_array_equal(voice, actual*.25)
        np.testing.assert_array_equal(actual[:rate//4], data[:rate//4])
        np.testing.assert_array_equal(actual[-rate//4:], data[-rate//4:])
        assert np.argmax(abs(actual[:, 0])) == rate//2
        assert np.max(abs(actual[:, 0])) == np.max(abs(data[:, 0]))
    assert validate_overlap_attacks(clips, [edge])[0]['maximum_pair_error_seconds'] == 0


@pytest.mark.parametrize('failure', ['missing', 'error', 'stale'])
def test_unconfirmed_change_restores_deck_and_voice(tmp_path, failure):
    clip, measure, data = probe(tmp_path, 'head', 48000, 112)
    before = deepcopy(clip)

    def rejected(path, warp, rate):
        if failure == 'error':
            raise OSError('probe failed')
        if failure == 'stale':
            return before['warp']['post_render_transient_audit']['final']
        audit = measure(path, warp, rate)
        audit['measured'].pop()
        return audit

    if failure == 'error':
        with pytest.raises(OSError, match='probe failed'):
            tighten_deck(clip, 48000, rejected)
    else:
        tighten_deck(clip, 48000, rejected)
    assert clip == before
    np.testing.assert_array_equal(sf.read(clip['audio_path'])[0], data)
    np.testing.assert_array_equal(sf.read(clip['aligned_vocal_path'])[0], data*.25)


def test_late_body_cannot_move_an_on_time_attack():
    p = dict(role='tail', beat=1, view='primary', delay_seconds=0, grid_output_seconds=.5)
    body = dict(p, view='bass_body', delay_seconds=.0029)
    assert not list(_proposals({'measured': [p, body]}, 48000))
    assert not list(_proposals({'measured': [body]}, 48000))


def test_only_independently_confirmed_front_is_kept(tmp_path):
    rate = 48000
    clip, _, original = probe(tmp_path, 'head', rate, 100)
    targets = [rate//4, 3*rate//4]
    original[rate//2+100] = 0
    for target in targets:
        original[target+100] = [.4, -.29]
    sf.write(clip['audio_path'], original, rate, subtype='FLOAT')
    sf.write(clip['aligned_vocal_path'], original*.25, rate, subtype='FLOAT')
    calls = []

    def measure(path, warp, rate):
        data = sf.read(path, dtype='float32')[0]
        points = []
        for beat, target in enumerate(targets, 1):
            observed = int(np.abs(data[target-200:target+200, 0]).argmax())+target-200
            delay = (observed-target)/rate
            p = dict(role='head', beat=beat, expected_seconds=target/rate, grid_output_seconds=target/rate,
                     observed_seconds=observed/rate, delay_seconds=delay)
            points += [dict(p, view='primary'), dict(p, view='pcm_initial_front',
                           expected_output_frame=target, observed_output_frame=observed)]
            if beat == 2 and observed != target:
                points.append(dict(p, view='initial_front'))
        calls.append(len(points))
        return dict(measured=points, maximum_measured_drift_seconds=max(abs(p['delay_seconds']) for p in points),
                    all_interior_beats_verified=True)

    warp = clip['warp']
    warp['source_kick_alignment']['head']['events'].append(dict(beat=2))
    warp['post_render_transient_audit']['final'] = measure(clip['audio_path'], warp, rate)
    tighten_deck(clip, rate, measure)
    assert calls == [5, 4, 5]
    assert [p['beat'] for p in warp['verified_integer_translations']['events']] == [1]
    audio = sf.read(clip['audio_path'], dtype='float32')[0]
    assert audio[targets[0], 0] == original[targets[0]+100, 0]
    np.testing.assert_array_equal(audio[rate//2:], original[rate//2:])
    np.testing.assert_array_equal(sf.read(clip['aligned_vocal_path'])[0], audio*.25)
