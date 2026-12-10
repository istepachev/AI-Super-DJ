"""The established native clock is versioned independently of PCM decoding."""
import pytest

from superdj.execution import cached, execution, key_for
from superdj.render_index import enable, indexed_source_call


@pytest.mark.parametrize('stage', ['native_clock', 'source_controls', 'source_references', 'sync_windows'])
def test_native_index_does_not_replay_legacy_or_different_engine(stage, tmp_path, monkeypatch):
    source = tmp_path / 'source.wav'
    source.write_bytes(b'checked source')
    dependencies = {'pcm': source, 'rate': 48000}
    calls = []
    with execution(scratch_root=tmp_path) as session:
        index = enable(session, 'canonical clock')
        old_key = key_for({'stage': stage, 'dependencies': dependencies})
        index._remember(old_key, {'front': 'legacy'}, metadata_only=True, required=False, stage=stage)
        engine = ['a' * 64]
        real_engine = session.objects.engine_for
        monkeypatch.setattr(session.objects, 'engine_for', lambda name: engine[0] if name == stage else real_engine(name))

        def produce():
            calls.append(engine[0]); return {'front': engine[0]}

        def run():
            return cached(stage, dependencies, produce, session.work)

        assert run() == {'front': 'a' * 64}
        index.results.clear(); index.result_bytes = 0
        assert run() == {'front': 'a' * 64}  # disk, not just RAM reuse
        engine[0] = 'b' * 64
        assert run() == {'front': 'b' * 64}
        assert run() == {'front': 'b' * 64}
        assert calls == ['a' * 64, 'b' * 64]


def test_other_measurements_and_decode_are_not_rekeyed(tmp_path, monkeypatch):
    with execution(scratch_root=tmp_path) as session:
        index = enable(session, 'canonical clock')
        stage_engine_calls = []
        monkeypatch.setattr(index, '_stage_engine', lambda name: stage_engine_calls.append(name) or 'a' * 64)
        delegated = []

        def ordinary(stage, deps, produce, owned):
            delegated.append(stage); return produce()

        for stage in ('phrase_repeat', 'prepared_measurements'):
            assert index.cached(ordinary, stage, {'exact': True}, lambda: {'old': True}, session.work) == {'old': True}
            assert index.cached(ordinary, stage, {'exact': True}, lambda: pytest.fail('must reuse'), session.work) == {'old': True}
        assert index.cached(ordinary, 'decode', {'exact': True}, lambda: 'normal decoder', session.work) == 'normal decoder'
        assert stage_engine_calls == []
        assert delegated == ['phrase_repeat', 'prepared_measurements', 'decode']


@pytest.mark.parametrize('artifact_field', ['canonical_front_attack_templates_path', 'canonical_initial_front_attack_templates_path'])
def test_native_index_binds_corrected_ledger_and_exact_front_wave(artifact_field, tmp_path):
    calls = []
    with execution(scratch_root=tmp_path) as session:
        enable(session, 'canonical clock')
        audio = session.work / 'checked.wav'
        audio.write_bytes(b'checked source')
        artifact = session.work / 'canonical-front.npz'

        def produce(path, warp, rate, evidence):
            binding = evidence['tail']['confirmed_native_onset_grid']['binding_sha256']
            calls.append(binding)
            artifact.write_bytes(binding.encode('ascii'))
            warp['confirmed_native_onset_grid'] = binding
            return {artifact_field: str(artifact)}

        def run(binding):
            warp = {'initial': [0, 1]}
            evidence = {'tail': {'confirmed_native_onset_grid': {'binding_sha256': binding}}}
            assert indexed_source_call('source_controls', produce, str(audio), warp, 48000, evidence) == {artifact_field: str(artifact)}
            assert warp['confirmed_native_onset_grid'] == binding

        a, b = 'a' * 64, 'b' * 64
        run(a); run(a); run(b)
        assert calls == [a, b]
        artifact.write_bytes(b'improper replacement')
        run(b)
        assert calls == [a, b, b]


def test_native_index_does_not_cache_missing_canonical_front(tmp_path):
    with execution(scratch_root=tmp_path) as session:
        enable(session, 'canonical clock')
        calls = []
        artifact = session.work / 'missing-front.npz'

        def produce():
            calls.append(1)
            return {'canonical_front_attack_templates_path': str(artifact)}

        for _ in range(2):
            assert cached('source_controls', {'exact': True}, produce, session.work) == {'canonical_front_attack_templates_path': str(artifact)}
        assert len(calls) == 2
