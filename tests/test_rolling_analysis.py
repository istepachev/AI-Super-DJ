from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from superdj import execution, finishing, quality, resources, rolling_stems
from superdj.storage_budget import StorageLimitError
from superdj.sync import shared_clock


@pytest.mark.parametrize('rate', [44100, 48000])
@pytest.mark.parametrize('start,end', [(106, 109), (109, 106), (122, 122)])
def test_each_quarter_including_bar_15_is_on_the_integrated_clock(rate, start, end):
    clock = shared_clock(start, end, 64, rate)
    frames = np.asarray(clock['beat_output_frames'])
    assert len(frames) == 65 and frames[0] == 0 and frames[-1] == clock['frames']
    assert np.all(np.diff(frames) > 0)
    # Integrate tempo independently up to each half-sample boundary.
    for delta, direction in [(-.5, -1), (.5, 1)]:
        z = (frames + delta) / clock['frames']
        phase = 128 * (start * z + (end - start) * (z**3 - z**4 / 2)) / (start + end)
        assert np.all(direction * (phase - np.arange(65)) >= -1e-10)
    assert clock['pitch_preserved'] and not clock['acoustic_alignment_verified']


def test_source_stems_exist_only_during_use_and_must_match_pcm(tmp_path, monkeypatch):
    config = {'include_drums': True}
    monkeypatch.setattr(rolling_stems, 'configuration', lambda: config)
    monkeypatch.setattr(rolling_stems, 'ffmpeg_executable', str)
    source = tmp_path / 'input.wav'
    data = np.random.default_rng(42).uniform(-.5, .5, (1024, 2)).astype('float32')
    sf.write(source, data, 44100, subtype='FLOAT')
    original = execution.sha256(source)
    record = {'path': str(source), 'provenance': {'source_sha256': original}}

    def separate(path, digest, folder, settings, decoder):
        assert Path(path) == source and digest == original
        info = {'frames': len(data), 'sample_rate': 44100, 'profile': [{'time': 0.0}]}
        for key in ('path', 'drums_path'):
            target = folder / (key + '.wav')
            sf.write(target, data if key == 'drums_path' else -data, 44100, subtype='FLOAT')
            info[key] = str(target)
        return info

    monkeypatch.setattr(rolling_stems, 'separate', separate)
    record['vocal_stem'] = rolling_stems.analyze_stems(source, original, tmp_path, config, 'decoder')
    assert not list(tmp_path.glob('source-stems-*'))
    assert 'path' not in record['vocal_stem']
    with rolling_stems.live_record(record, tmp_path, 'decoder') as restored:
        assert all(Path(restored['vocal_stem'][key]).is_file() for key in ('path', 'drums_path'))
    data[520, 1] += .001
    with pytest.raises(ValueError, match='stem PCM differs'):
        with rolling_stems.live_record(record, tmp_path, 'decoder'):
            pytest.fail('A changed stem must never reach preparation')
    assert not list(tmp_path.glob('source-stems-*'))
    assert execution.sha256(source) == original
    source.write_bytes(b'changed source')
    with pytest.raises(ValueError, match='changed since analysis'):
        with rolling_stems.live_record(record, tmp_path, 'decoder'):
            pytest.fail('A changed recording must be reanalyzed')


def test_rolling_preflight_accounts_for_live_decks_and_the_growing_set(tmp_path, monkeypatch):
    machine = dict(cpu_threads=8, available_memory_bytes=32 * resources.GIB,
                   total_memory_bytes=64 * resources.GIB, gpus=[], cuda_probe='unknown')
    session = SimpleNamespace(work_budget=SimpleNamespace(maximum=7_000_000_000))
    monkeypatch.setattr(execution, 'current', lambda: session)
    controls = dict(output=tmp_path, machine=machine, jobs=1, cpu_jobs=1,
                    probe=lambda p: (320., 44100), disk=lambda p: (tmp_path, 'one', 100 * resources.GIB))
    inputs = [str(n) for n in range(34)]
    resources.preflight(inputs, rolling_storage=True, **controls)
    with pytest.raises(StorageLimitError):
        resources.preflight(inputs, rolling_storage=False, **controls)
    with pytest.raises(StorageLimitError):
        resources.preflight(inputs * 3, rolling_storage=True, **controls)


@pytest.mark.parametrize('fail', [False, True])
def test_nested_recovery_uses_short_pair_paths_and_retires_them(tmp_path, monkeypatch, fail):
    from superdj import percussion, stems
    scratch = tmp_path / 's'
    scratch.mkdir()
    session = SimpleNamespace(root=scratch)
    monkeypatch.setattr(execution, 'current', lambda: session)
    monkeypatch.setattr(stems, 'configuration', lambda: {'include_drums': True, 'device': 'cpu'})
    deep = tmp_path / ('long-' * 30) / 'alternative-1' / 'percussion-fronts-01-legacy-middle'
    audit = deep / 'retained-power' / 'own-confirm-0'
    captured = []

    def separate(source, digest, cache, config, ffmpeg):
        assert source.parent == cache and cache.parent == scratch
        assert len(str(source)) < len(str(audit / source.name))
        assert len(digest) == 64 and source.stem.endswith(digest)
        captured.append(source)
        if fail:
            raise RuntimeError('interrupted estimate')
        return {'drums_path': str(source), 'provenance': {'executed': True}}

    monkeypatch.setattr(stems, 'separate', separate)
    signal = np.random.default_rng(42).standard_normal((1024, 2)).astype('float32')
    from contextlib import nullcontext
    with pytest.raises(RuntimeError, match='interrupted') if fail else nullcontext():
        with percussion.rolling_pair(deep):
            result, _ = percussion.final_drum_estimates(signal, -signal, 44100, audit)
            np.testing.assert_array_equal(result['drums_out'], signal)
            np.testing.assert_array_equal(result['drums_in'], -signal)
            assert all(p.exists() for p in captured)
    assert captured and not any(p.exists() for p in captured)
    assert not list(scratch.iterdir()) and percussion._rolling_pair.get() is None


def test_clock_reuses_one_verified_drum_source_for_both_roles(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from superdj import source_clock
    calls = []

    @contextmanager
    def live(record, directory, ffmpeg):
        calls.append('open')
        try:
            yield {'vocal_stem': {'drums_path': str(tmp_path / 'actual.wav')}}
        finally:
            calls.append('release')

    def measure(path, times, **kwargs):
        calls.append((Path(path).name, int(times[0])))
        return None

    monkeypatch.setattr(rolling_stems, 'live_record', live)
    monkeypatch.setattr(source_clock, 'calibrate_window', measure)
    row = {'path': str(tmp_path / 'full.wav'), 'kick_evidence': {'head': {}, 'tail': {}},
           'vocal_stem': {'rolling_stems': {'pcm': {'drums_path': 'expected'}}}}
    def window(start):
        return {'b': SimpleNamespace(times=np.arange(start, start + 5), clock={})}
    source_clock.calibrate_render_windows({'b': row}, {}, ['b'], window(1), window(100),
                                          {}, [], [], ffmpeg='ffmpeg', directory=tmp_path)
    assert calls == ['open', ('actual.wav', 1), ('actual.wav', 100), 'release']


@pytest.mark.parametrize('corrupt', [False, True])
@pytest.mark.parametrize('transfer', [False, True])
def test_promoted_flac_checked_against_pcm_before_encoding(tmp_path, monkeypatch, corrupt, transfer):
    samples = np.random.default_rng(9).integers(-8000, 8000, (2000, 2), dtype=np.int32) * 256
    digest = sha256(samples.astype('<i4').tobytes()).hexdigest()
    if corrupt:
        samples[-1, 1] += 256
    master = tmp_path / 'private.flac'
    sf.write(master, samples, 44100, subtype='PCM_24')
    proof = {'verified_frames': len(samples), 'pcm_s32le_sha256': digest}
    rendered = {'channels': 2, 'total_frames': len(samples), 'sample_rate': 44100}
    monkeypatch.setattr(quality, 'measure_audio', lambda path, **kw: {
        'true_peak_dbfs': -3., 'decoded_samples': len(samples), 'path': str(path)})
    monkeypatch.setattr('superdj.integrity.verify_master_rhythm', lambda *args: {'verified': True})
    output = tmp_path / 'out'

    def finish():
        return finishing.finish_verified('premix', master, rendered, output, 'test', mp3=False,
                                         parallel=transfer, compressed_master_proof=proof, consume_private_master=transfer)

    if corrupt:
        with pytest.raises(ValueError, match='quantized PCM'):
            finish()
        assert not (output / 'test.flac').exists()
        assert master.exists()
    else:
        _, exports = finish()
        assert master.exists() is not transfer
        master.unlink(missing_ok=True)
        assert exports['flac']['master_pcm_verification']['pcm_s32le_sha256'] == digest
        np.testing.assert_array_equal(sf.read(output / 'test.flac', dtype='int32')[0], samples)
