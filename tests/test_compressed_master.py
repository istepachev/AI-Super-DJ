"""Verify the optional compact master's exact PCM with in-memory fixtures."""

import io
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import soundfile as sf

from superdj import stream_master as master


def _audio(samples, block):
    return SimpleNamespace(frames=len(samples), channels=samples.shape[1], rate=48000, block=block,
                           blocks=lambda: (samples[start:start+block] for start in range(0, len(samples), block)))


def _pcm(media):
    media.seek(0)
    with sf.SoundFile(media) as stream:
        return stream.read(dtype='int32', always_2d=True)


class CompressedMasterTests(TestCase):
    def test_lossless_private_master_matches_stock_quantization(self):
        unit = 2.**-23
        values = np.asarray([-1.01, -1.0, -1.0+unit/2, -17.5*unit, -.5*unit, -0.0,
                             .5*unit, 1.5*unit, 17.5*unit, 1.0-unit/2, 1., 1.01])
        borders = np.concatenate((values, np.nextafter(values, -np.inf), np.nextafter(values, np.inf)))
        random_values = np.random.default_rng(42).uniform(-.88, .88, 13200)
        data = np.concatenate((borders, random_values))
        for channels, block in ((1,17), (2,1023), (2,65536)):
            with self.subTest(channels=channels, block=block):
                samples = data.reshape(-1,channels)
                reference, raw = io.BytesIO(), io.BytesIO()
                audio = _audio(samples, block)
                master.write_dithered(audio, reference, seed=511)
                output = master._BoundedFlacOutput(raw, 100000)
                digest = master.write_dithered(audio, output, seed=511, compressed_pcm=True)
                output.flush()
                self.assertFalse(output.exceeded)
                np.testing.assert_array_equal(_pcm(reference),_pcm(raw))
                raw.seek(0)
                verified = master._verify_private_master(raw, digest, frames=len(samples), channels=channels,
                                                          rate=audio.rate)
                self.assertEqual(verified['verified_frames'], len(samples))
                raw.seek(0)
                with self.assertRaisesRegex(ValueError, 'differs from'):
                    master._verify_private_master(raw, '0'*64, frames=len(samples), channels=channels,
                                                  rate=audio.rate)
                output.detach()

    def test_private_codec_refuses_beyond_its_actual_extent(self):
        data = np.random.default_rng(16).uniform(-.98,.98,(4000,2))
        raw = io.BytesIO()
        maximum = 1024
        output = master._BoundedFlacOutput(raw, maximum)
        try:
            master.write_dithered(_audio(data,127),output,seed=5,compressed_pcm=True)
        except (AssertionError, sf.LibsndfileError):
            self.assertTrue(output.exceeded)
        output.flush()
        self.assertTrue(output.exceeded)
        self.assertLessEqual(len(raw.getvalue()), maximum)
        output.detach()

    def test_compact_admission_has_a_distinct_enforced_output_bound(self):
        from superdj.resources import GIB, admit_master
        from superdj.storage_budget import StorageLimitError, WorkBudget

        frames = 5220*48000
        bound = 6*frames + ((frames+255)//256)*128 + 1048576
        budget = WorkBudget(bound + 8*1024**2)
        session = SimpleNamespace(work_budget=budget)
        with patch('superdj.execution.current', return_value=session):
            with self.assertRaisesRegex(ValueError, 'explicitly selected replay'):
                admit_master(frames,48000,memory=2*GIB,compressed_pcm=True)
            with self.assertRaises(StorageLimitError):
                admit_master(frames,48000,memory=2*GIB,replay_pcm=True)
            compact = admit_master(frames,48000,memory=2*GIB,replay_pcm=True,compressed_pcm=True)
        self.assertEqual(compact['maximum_master_bytes'], bound)
        self.assertTrue(compact['replayed_exact_stages'])
        self.assertTrue(compact['compressed_private_master'])
