"""Exercise rolling retries with deterministic non-musical PCM probes."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from superdj.render import _copy_region
from superdj.rolling_premix import RollingPremix
from superdj.rolling_prefix import deck_digest, dependency, local_retries
from superdj.transition_quality import TransitionFailure


def test_native_dependencies_keep_the_full_clock_and_source(tmp_path):
    record = {'path': str(tmp_path/'input'), 'provenance': {'source_sha256': '0123'}}
    key = dependency(record, 1, {'beat': 1.0}, 'r2')
    assert key != dependency(record, 1, {'beat': 1.000000001}, 'r2')
    assert key != dependency(record, 1, {'beat': 1.0}, 'r3')
    assert dependency(dict(record, timeline_edit={'start': 0.1})) is None
    assert dependency({'path': record['path']}) is None


@pytest.mark.parametrize('change', ['last', 'middle', 'first', 'source', 'prefix', 'quit',
                                    'subfolder', 'escape', 'collision', 'unshared'])
def test_prefix_is_scoped_checked_and_sample_exact(tmp_path, change):
    rate = 48000
    rng = np.random.default_rng(128)
    decks = [rng.uniform(-.3, .3, (2048, 2)).astype('<f4') for _ in range(5)]
    joins = [rng.uniform(-.3, .3, (128, 2)).astype('<f4') for _ in range(4)]
    keys = []
    for i, block in enumerate(decks):
        original = tmp_path / f'source-{i}.raw'
        original.write_bytes(block.tobytes())
        keys.append((str(original), sha256(block.tobytes()).hexdigest(), str(i)))
    partial = tmp_path / 'premix.partial.wav'

    def assemble(prefix, directory, keys, stop=None):
        directory.mkdir()
        clips, blends, warnings = [], [], []
        edges = [{'overlap_frames': 128} for _ in joins]
        writer = RollingPremix(partial, directory, rate, None, _copy_region)
        start = writer.resume(prefix, keys, clips, edges, blends, warnings)
        with writer:
            for i in range(start, len(decks)):
                if stop == i:
                    raise TransitionFailure('a', 'b', 'probe')
                path = directory / f'track-{i+1:02d}-warped.wav'
                sf.write(path, decks[i], rate, subtype='FLOAT')
                clip = {'id': str(i), 'audio_path': str(path), 'output_frames': len(decks[i])}
                if start and i == start:
                    assert deck_digest(clip) == writer.frontier
                elif i:
                    mix = directory / f'verified-overlap-{i:02d}.wav'
                    sf.write(mix, joins[i-1], rate, subtype='FLOAT')
                    blends.append({'path': str(mix), 'pcm_sha256': sha256(joins[i-1].tobytes()).hexdigest()})
                clips.append(clip)
                warnings.append(str(i))
                writer.append(i, clip, {}, edges[i-1] if i else None,
                              128 if i < 4 else 0, blends[i-1] if i else None,
                              key=keys[i], warnings=[str(i)])
        assert warnings == [str(i) for i in range(len(decks))]
        return start, writer.digest.hexdigest(), [c['set_start_frame'] for c in clips], edges

    moving = change in ('subfolder', 'escape', 'collision', 'unshared')
    root = tmp_path / 'series'
    if moving:
        partial = root / 'first' / partial.name
        partial.parent.mkdir(parents=True)
    shared = root if moving and change != 'unshared' else None
    with local_retries(True, shared_root=shared) as prefix:
        _, *expected = assemble(prefix, tmp_path/'reference', keys)
        data = sf.read(partial, dtype='float32')[0]
        partial.unlink()
        with pytest.raises(TransitionFailure):
            assemble(prefix, tmp_path/'initial', keys, stop=4)
        assert partial.exists()
        if moving:
            saved = partial
            partial = (tmp_path if change == 'escape' else root) / 'second' / saved.name
            partial.parent.mkdir()
            if change == 'collision':
                partial.write_bytes(b'other proposal')
            if change != 'subfolder':
                with pytest.raises(ValueError, match='cannot transfer'):
                    assemble(prefix, tmp_path/'blocked', keys)
                assert prefix.path == saved and saved.exists()
                if change == 'collision':
                    assert partial.read_bytes() == b'other proposal'
                else:
                    assert not partial.exists()
            else:
                keys[4] = (*keys[4][:2], 'different join')
                with local_retries(True) as inner:
                    assert inner is prefix
                    start, *actual = assemble(inner, tmp_path/'retry', keys)
                assert not saved.exists() and start == 3 and actual == expected
                np.testing.assert_array_equal(sf.read(partial, dtype='float32')[0], data)
        elif change == 'source':
            Path(keys[1][0]).write_bytes(b'changed source')
            with pytest.raises(ValueError, match='Original source changed'):
                assemble(prefix, tmp_path/'retry', keys)
        elif change == 'prefix':
            with partial.open('r+b') as raw:
                raw.seek(-8, 2)
                raw.write(b'changed!')
            with pytest.raises(ValueError, match='contents changed'):
                assemble(prefix, tmp_path/'retry', keys)
            with pytest.raises(ValueError, match='replaced'):
                prefix.discard()
            assert partial.exists()
            prefix.path = None  # do not let the context retire a replaced test file
        elif change != 'quit':
            i = {'first': 0, 'middle': 2, 'last': 4}[change]
            keys[i] = (*keys[i][:2], 'new-clock')
            start, *actual = assemble(prefix, tmp_path/'retry', keys)
            assert start == max(0, i-1)
            assert actual == expected
            np.testing.assert_array_equal(sf.read(partial, dtype='float32')[0], data)
    if change in ('source', 'quit'):
        assert not partial.exists()


def test_full_render_recovers_without_replaying_verified_pcm(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from functools import partial
    import os
    import shutil

    from superdj import adapters
    from superdj.execution import sha256 as file_digest
    from superdj.render import render_plan

    exe = os.getenv('SUPERDJ_FFMPEG') or shutil.which('ffmpeg')
    if not exe:
        pytest.skip('ffmpeg needed for the real PCM reader')
    rng = np.random.default_rng(140)
    rate = 8000
    rows = []
    calls = []

    @contextmanager
    def prepare(record, directory):
        calls.append(record['id'])
        if record['id'] == 'e' and calls.count('e') == 1:
            raise TransitionFailure('d', 'e', 'last input needs another window')
        yield {'path': record['path']}

    monkeypatch.setattr(adapters, 'single_preparation', prepare)
    for name, bpm in zip('abcde', [174, 128, 174, 128, 174]):
        path = tmp_path / (name + '.wav')
        sf.write(path, rng.normal(0, .05, (90*rate, 2)), rate, subtype='FLOAT')
        beats = np.arange(.25, 89.9, 60 / bpm)
        rows.append(dict(id=name, path=str(path), bpm=bpm, duration=90, beats=beats.tolist(),
                         downbeats=beats[::4].tolist(), grid_status='reviewed', grid_confidence=1.,
                         grid={'meter': 4, 'human_reviewed': True},
                         provenance={'source_sha256': file_digest(path)}))
    plan = {'order': list('abcde'), 'edges': [
        {'from': a['id'], 'to': b['id'], 'tempo_reset': True,
         'tempo': {'beatmatch_possible': False, 'target_bpm': None},
         'cue_locks': {'outgoing_end_seconds': a['downbeats'][-1],
                       'incoming_start_seconds': b['downbeats'][8]}}
        for a, b in zip(rows, rows[1:])]}
    options = dict(sample_rate=rate, ffmpeg=exe, tempo_conflict_policy='echo_bridge',
                   rolling_storage=True, prepare_on_demand=partial(prepare))
    with local_retries(True):
        with pytest.raises(TransitionFailure, match='last input'):
            render_plan(plan, rows, {}, tmp_path/'result.wav', tmp_path/'attempt', **options)
        proof = render_plan(plan, rows, {}, tmp_path/'result.wav', tmp_path/'retry', **options)
    assert proof['assembly_verification']['reused_verified_chapters'] == 2
    assert calls == list('abcdecde')
    cold = render_plan(plan, rows, {}, tmp_path/'cold.wav', tmp_path/'cold', **options)
    assert proof['assembly_verification']['pcm_sha256'] == cold['assembly_verification']['pcm_sha256']
    assert [t['start_seconds'] for t in proof['tracks']] == [t['start_seconds'] for t in cold['tracks']]
    np.testing.assert_array_equal(sf.read(tmp_path/'result.wav')[0], sf.read(tmp_path/'cold.wav')[0])


def test_independent_programmes_never_inherit_an_unrelated_prefix(tmp_path):
    with local_retries(True, shared_root=tmp_path) as first:
        with local_retries(True, shared_root=tmp_path) as same:
            assert same is first
        (tmp_path / 'another').mkdir()
        with local_retries(True, shared_root=tmp_path/'another') as separate:
            assert separate is not first
        with local_retries(False) as inactive:
            assert inactive is None
        with local_retries(True) as continuation:
            assert continuation is first

def test_only_diagnostics_on_the_selected_adjacent_edges_are_ignored():
    record = {'path': 'a', 'provenance': {'source_sha256': '0123'}}
    edge = {'from': 'a', 'to': 'b', 'selected_immediate_rank': 2,
            'top3_candidates': [1], 'top7_candidates': [2], 'delay': 1.e-9}
    def signature(selected, *extra):
        return dependency(record, 'a', 0, {}, None, None, (), {}, None, None, None,
                          None, None, 0., [], [selected], *extra)
    report = dict(edge, selected_immediate_rank=1, top3_candidates=[], top7_candidates=[])
    assert signature(edge) == signature(report)
    assert edge['selected_immediate_rank'] == 2 and edge['top7_candidates'] == [2]
    assert signature(edge) != signature(dict(report, delay=1.e-10))
    assert signature(edge) != signature(dict(report, future_signal=True))
    assert signature(edge, None) != signature(report, None)
    assert dependency(record, [edge]) != dependency(record, [report])
