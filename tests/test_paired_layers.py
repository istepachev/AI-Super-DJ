"""Paired alignment, exact reviewed replay and actual source/PCM witnesses."""
from types import SimpleNamespace
import unittest

import numpy as np
import soundfile as sf

from superdj import paired_layers as layers
from superdj.sync import shared_clock


class PairedLayersTest(unittest.TestCase):
    def setUp(self):
        self.rate = 44100
        self.clock = shared_clock(128, 123, 8, self.rate)
        self.grid = self.clock["output_frames"]
        self.rng = np.random.default_rng(116)
        self.slot = 9
        self.target = self.grid[self.slot]
        self.shift = 1011
        self.a = np.zeros((self.grid[-1], 2), dtype="float32")
        self.b = self.a.copy()
        self.a[self.target+self.shift:self.target+self.shift+450] = self.rng.normal(0, .08, (450, 2))
        self.b[self.target:self.target+320] = self.rng.normal(0, .05, (320, 2))

    def observe(self, deck):
        return layers.observe(deck, deck, self.grid, self.grid, self.rate)

    def align(self, voice=None, rows=None):
        if rows is None:
            rows = [self.observe(x) for x in (self.a, self.b)]
        return layers.align_pair((self.a, self.b), (voice, None), rows, self.grid, self.rate)

    def test_isolated_stereo_is_translated_once_on_either_deck(self):
        old = self.a.copy()
        y, b, report = self.align()
        self.assertEqual(len(report["edits"]), 1)
        self.assertEqual(report["edits"][0]["deck"], "A")
        t = self.target
        self.assertLessEqual(abs(report["edits"][0]["before"]-self.shift), 2)
        self.assertGreater(np.max(abs(y[t-2:t+12])), .01)
        self.assertFalse(y[t+900:t+1600].any())
        np.testing.assert_array_equal(self.a, old)
        np.testing.assert_array_equal(b, self.b)
        self.a, self.b = self.b, self.a
        a, other, report = self.align()
        self.assertEqual(report["edits"][0]["deck"], "B")
        np.testing.assert_array_equal(other, y)
        np.testing.assert_array_equal(a, b)

    def test_stale_evidence_foreground_and_missing_peer(self):
        self.assertFalse(self.align(voice=self.a)[2]["edits"])
        rows = [self.observe(x) for x in (self.a, self.b)]
        self.b[self.target, 1] += .02
        self.assertFalse(self.align(rows=rows)[2]["edits"])
        self.b.fill(0)
        self.assertFalse(self.align()[2]["edits"])

    def test_repeated_displacement_does_not_quantize_native_swing(self):
        for slot in (self.slot-4, self.slot+4):
            t = self.grid[slot] + self.shift
            self.a[t:t+450] = self.rng.normal(0, .08, (450, 2))
        self.assertFalse(self.align()[2]["edits"])

    def test_full_band_move_protects_a_sustained_bass_note(self):
        time = np.arange(len(self.a))/self.rate
        self.a += (.04*np.sin(2*np.pi*71*time))[:, None]
        _, _, report = self.align()
        self.assertFalse(report["edits"])
        self.assertEqual(report["skipped"].get("unverified"), 1)

    def test_secondary_upper_onset_keeps_the_lower_attack(self):
        t = self.grid[10]
        n = len(self.a)
        z = np.arange(n)/self.rate
        a = np.repeat((.1*np.sin(2*np.pi*71*z)+.045*np.sin(2*np.pi*516*z))[:, None], 2, axis=1)
        a[t:t+720] += self.rng.normal(0, .012, (720, 2))
        a[t+257:t+977] += self.rng.normal(0, .10, (720, 2))
        self.a = a.astype("float32")
        self.b[t:t+500] = self.rng.normal(0, .05, (500, 2))
        y, _, report = self.align()
        hits = [e for e in report["edits"] if e["slot"] == 10]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["mode"], "upper")
        for r in hits[0]["verification"].values():
            self.assertEqual(r["lag"], 0)
        np.testing.assert_array_equal(y[t-4000:t-1000], self.a[t-4000:t-1000])
        np.testing.assert_array_equal(y[t+2100:t+4000], self.a[t+2100:t+4000])

    def test_exact_replay_rejects_changed_pcm_grid_and_edits(self):
        deck, other, report = self.align()
        self.assertEqual(len(report["edits"]), 1)
        pair = (self.a, self.b)
        review = dict(input=layers.pcm_key(pair, self.grid, self.rate),
                      output=layers.pcm_key((deck, other), self.grid, self.rate),
                      edits=report["edits"])
        y, b, log = layers.replay_reviewed(pair, self.grid, self.rate, review)
        np.testing.assert_array_equal(y, deck)
        np.testing.assert_array_equal(b, self.b)
        self.assertTrue(log["reviewed"])
        for bad in (dict(review, edits=[]), dict(review, edits=review["edits"]*2),
                    dict(review, output="0"*64)):
            with self.assertRaises(ValueError):
                layers.replay_reviewed(pair, self.grid, self.rate, bad)
        with self.assertRaises(ValueError):
            layers.replay_reviewed(pair, np.add(self.grid, 1), self.rate, review)
        self.a[0, 0] += .001
        with self.assertRaises(ValueError):
            layers.replay_reviewed(pair, self.grid, self.rate, review)

    def test_source_controls_and_native_offset_do_not_become_observations(self):
        silence = np.zeros_like(self.a)
        self.assertFalse(layers.observe(silence, self.a, self.grid, self.grid, self.rate))
        self.assertFalse(layers.observe(self.a, silence, self.grid, self.grid, self.rate))

    def test_trimmed_file_binds_the_actual_tail_origin(self):
        from io import BytesIO
        pad = 11743
        audio = np.pad(self.a, ((pad, 0), (0, 0)))
        def wave():
            f = BytesIO()
            sf.write(f, audio, self.rate, subtype="FLOAT", format="WAV")
            f.seek(0)
            return f
        mapping = [dict(output_seconds=(pos+pad)/self.rate, source_seconds=20+(pos+pad)/self.rate)
                   for pos in self.grid[::4]]
        warp = dict(input_output_beat_mapping=dict(tail=mapping), trim_start_seconds=20)
        windows = dict(tail=SimpleNamespace(clock=self.clock), head=None)
        result = layers.measure_windows(wave(), wave(), warp, windows, self.rate)
        self.assertEqual(result["tail"][0]["target"], self.target)
        self.assertEqual(result["tail"][0]["pcm"], self.observe(self.a)[0]["pcm"])
        mapping[0]["output_seconds"] += .01
        self.assertFalse(layers.measure_windows(wave(), wave(), warp, windows, self.rate))
