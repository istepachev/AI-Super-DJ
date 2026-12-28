from hashlib import sha256

import numpy as np
import pytest
import soundfile as sf

from superdj.integrity import WitnessWriter
from superdj.render import _copy_region
from superdj.rolling_premix import RollingPremix, append_chapter


@pytest.mark.parametrize('bad_digest', (False, True))
def test_rolling_premix_reads_back_before_retiring(tmp_path, bad_digest):
    rate = 48000
    track_paths = [tmp_path / f'track-{i:02d}-warped.wav' for i in (1, 2)]
    mix_path = tmp_path / 'verified-overlap-01.wav'
    assessment = tmp_path/'percussion-01'/'own-view'
    assessment.mkdir(parents=True)
    estimated = assessment/'drums.wav'
    notes = assessment/'analysis.json'
    notes.write_text('{}', encoding='utf-8')
    rng = np.random.default_rng(42)
    mixed = rng.uniform(-0.2, 0.2, (256, 2)).astype('<f4')
    sf.write(mix_path, mixed, rate, subtype='FLOAT')
    sf.write(estimated, mixed, rate, subtype='FLOAT')
    clips = []
    for i, path in enumerate(track_paths):
        samples = rng.uniform(-0.3, 0.3, (2048, 2)).astype('<f4')
        sf.write(path, samples, rate, subtype='FLOAT')
        clips.append({'id': str(i), 'audio_path': str(path), 'output_frames': len(samples)})
    edge = {'overlap_frames': len(mixed)}
    blend = {'path': str(mix_path), 'pcm_sha256': sha256(mixed.tobytes()).hexdigest()}
    reference = tmp_path / 'ordinary.wav'
    with sf.SoundFile(reference, 'w', samplerate=rate, channels=2, subtype='FLOAT') as raw:
        expected = WitnessWriter(raw)
        append_chapter(clips[0].copy(), {}, 0, len(mixed), None, None, expected, rate, _copy_region)
        append_chapter(clips[1].copy(), {}, len(mixed), 0, blend, edge.copy(), expected, rate, _copy_region)
    if bad_digest:
        blend['pcm_sha256'] = 'f' * 64
    pcm = tmp_path / 'rolling.wav'

    def run():
        with RollingPremix(pcm, tmp_path, rate, None, _copy_region) as rolling:
            rolling.append(0, clips[0], {}, None, len(mixed), None)
            assert not track_paths[0].exists()
            assert mix_path.is_file() and track_paths[1].is_file()
            rolling.append(1, clips[1], {}, edge, 0, blend)
            return rolling

    if bad_digest:
        with pytest.raises(ValueError, match='readback differs'):
            run()
        assert mix_path.is_file() and track_paths[1].is_file()
        assert estimated.is_file()
        assert not pcm.exists()
    else:
        rolling = run()
        assert rolling.frames == expected.frames
        assert rolling.digest.hexdigest() == expected.digest.hexdigest()
        np.testing.assert_array_equal(sf.read(pcm)[0], sf.read(reference)[0])
        assert not mix_path.exists() and not track_paths[1].exists()
        assert not estimated.exists() and notes.is_file()
        assert clips[1]['set_start_frame'] == 2048 - len(mixed)
