"""Numerical regression tests for observation and attack transport."""
import unittest

import numpy as np

from superdj.review_percussion import measure_native, _repeated_events, _attack_evidence, _ranked_peaks
from superdj.review_stretch import render_landmarks, verify_landmarks
from superdj.review_verify import search_attack, separated_witness, spectral_witness
from superdj.review_events import analyze_percussion, recover_contexts
from superdj.review_precursors import refine_events
from superdj.review_witness import fuse_observations


class TestBeatEvidence(unittest.TestCase):
    rate = 24000

    def test_equal_saturated_peaks_prefer_first_plateau_centre(self):
        s = np.zeros(44)
        s[5:11] = s[13:16] = 63
        self.assertEqual(list(_ranked_peaks(s, 19)), [7])
        s[12:16] = 64
        self.assertEqual(list(_ranked_peaks(s, 19)), [13])
        s[32] = 64
        self.assertEqual(list(_ranked_peaks(s, 19)), [13, 32])

    def setUp(self):
        self.rng = np.random.default_rng(245)
        self.samples = np.zeros((44000, 2), np.float32)
        self.grid = np.arange(5000, 41000, 3000, dtype=int)

    def observations(self, source, drum, delay=0):
        raw = measure_native(source, self.grid, self.rate)
        other = measure_native(drum, self.grid-delay, self.rate)
        return fuse_observations(source, drum, raw, other, self.rate, drum_start=delay)

    def test_silence_tone_noise_do_not_turn_into_beats(self):
        for data in (self.samples,
                     np.tile(np.sin(.025*np.arange(len(self.samples)))[:, None]*.035, (1,2)),
                     self.rng.normal(0, .03, self.samples.shape)):
            self.assertFalse(any(w['event'] for w in self.observations(data,data)))

    def test_independent_divisions_advance_delay_and_rests(self):
        offsets = {0: 302, 1: -234, 2: 81, 3: 551, 7: -56, 11: -312}
        for slot, shift in offsets.items():
            frame = self.grid[slot]+shift
            self.samples[frame:frame+450] = self.rng.normal(0, .08, (450,2))
        observed = self.observations(self.samples, self.samples[1200:],1200)
        self.assertEqual([w["slot"] for w in observed if w["event"]],list(offsets))
        for i, shift in offsets.items():
            self.assertLess(abs(observed[i]["frame"]-self.grid[i]-shift), 24)
        combined = analyze_percussion(self.samples, self.samples[1200:],
                                      self.grid, self.rate, drum_start=1200)
        self.assertEqual([q.get("frame") for q in observed], [q.get("frame") for q in combined])
        with self.assertRaises(ValueError):
            analyze_percussion(self.samples, self.samples, self.grid, self.rate, drum_start=1)

    def test_contexts_are_distinct_and_cannot_supply_missing_audio(self):
        p = self.grid[2]+221
        self.samples[p:p+430] = self.rng.normal(0,.06,(430,2))
        measured = measure_native(self.samples, self.grid, self.rate)
        blank = measure_native(np.zeros_like(self.samples), self.grid, self.rate)

        def attempt(main, offsets):
            return recover_contexts(self.samples, main, measured, blank, self.rate,
                                    ((start, self.samples[start:]) for start in offsets))

        self.assertFalse(attempt(self.samples,[700,700])[2]["event"])
        self.assertFalse(attempt(np.zeros_like(self.samples),[700,900])[2]["event"])
        result = attempt(self.samples,[700,900])
        self.assertEqual([w["slot"] for w in result if w["event"]],[2])
        self.assertEqual(result[2]["reason"],"context_repeat")
        self.assertLess(abs(result[2]["frame"]-p),24)
        self.assertIsNone(blank[2]["event"])

    def test_model_alone_is_not_a_hit(self):
        wrong = self.samples.copy()
        wrong[7800:8200] = self.rng.normal(0,.1,(400,2))
        self.assertFalse(any(w["event"] for w in self.observations(self.samples, wrong)))
        self.samples[7800:8200] = self.rng.normal(0,.1,(400,2))
        self.assertFalse(any(w["event"] for w in self.observations(self.samples, wrong)))

    def test_hold_out_full_bar_and_reject_missing_hits(self):
        q = np.arange(5000, 165000, 10000)
        x = np.zeros((170000,2),np.float32)
        probe = self.rng.normal(0, .05, (720,2))
        for i, pos in enumerate(q):
            if i!=9:
                x[pos:pos+len(probe)] = probe
        seen = _repeated_events(x,q,self.rate)
        self.assertNotIn(9,seen)
        self.assertGreaterEqual(len(seen),12)
        self.assertTrue(all(w["peer_bars"] == 3 for w in seen.values()))
        # Four very similar observations in one bar cannot confirm each other.
        x[q[4]-2000:] = 0
        self.assertFalse(_repeated_events(x,q,self.rate))

    def test_tail_match_without_leading_edge_is_not_evidence(self):
        ref = self.rng.normal(0,.05,(2400,3))
        view = ref.copy()
        view[1200:1344] = 0
        self.assertIsNone(_attack_evidence(ref,view,0,0,self.rate))

    def test_clipped_first_beat_does_not_disable_the_following_bars(self):
        ticks = np.arange(80, dtype=int)*3000
        pcm = np.zeros((248000, 2), np.float32)
        pattern = self.rng.normal(0, .05, (720,2))
        for frame in ticks[::4]:
            pcm[frame:frame+len(pattern)] = pattern
        data = measure_native(pcm, ticks, self.rate)
        self.assertEqual(data[0]['reason'], 'boundary')
        self.assertTrue(all(d['reason']=='recurrent' for d in data[4::4]))
        self.assertTrue(all(d['event']['peer_bars']==4 for d in data[4::4]))

    def test_no_refinement_on_absent_observations(self):
        data = measure_native(self.samples,self.grid,self.rate)
        out = refine_events(self.samples,self.samples,data,data,data,self.rate)
        self.assertEqual(out,data)
        self.assertIsNot(out,data)

    def test_inconsistent_clock_does_not_reuse_results(self):
        data = measure_native(self.samples,self.grid,self.rate)
        wrong = [dict(r,guide=r["guide"]+1) for r in data]
        with self.assertRaises(ValueError):
            fuse_observations(self.samples,self.samples,data,wrong,self.rate)
        for corrupt in (self.grid[:-1], self.grid[::-1], self.grid.astype(float)):
            with self.assertRaises(ValueError):
                measure_native(self.samples,corrupt,self.rate)


class TestPreservedStereo(unittest.TestCase):
    rate = 24000

    def setUp(self):
        self.x = np.random.default_rng(741).uniform(-.1,.1,(18400,2)).astype(np.float32)
        self.map = [(1200,0),(4700,2811),(6721,5750),(13270,12950),(16730,15120)]

    def test_unknown_lag_recovery_including_first_frame(self):
        y, joins = render_landmarks(self.x,self.map,self.rate)
        self.assertGreater(joins,0)
        self.assertEqual(len(y), self.map[-1][1])
        self.assertEqual(verify_landmarks(self.x,y,self.map[:-1],self.rate),[t for s,t in self.map[:-1]])
        for s,t in self.map[:-1]:
            self.assertEqual(search_attack(self.x,s,y,t,self.rate)["frame"],t)
        shifted = np.roll(y,71,axis=0)
        self.assertEqual(search_attack(self.x,4700,shifted,2811,self.rate)["frame"],2882)
        with self.assertRaises(ValueError):
            verify_landmarks(self.x,shifted,self.map[:-1],self.rate)
        y[2811,1] += .01
        with self.assertRaises(ValueError):
            verify_landmarks(self.x,y,self.map[:-1],self.rate)

    def test_silence_and_invalid_map(self):
        y, _ = render_landmarks(np.zeros_like(self.x), self.map,self.rate)
        self.assertFalse(np.any(y))
        self.assertIsNone(search_attack(np.zeros_like(self.x),4700,y,2811,self.rate))
        for points in ([(0,1),(2000,2000)],[(0,0),(30,48)],[(0,0),(20000,20000)],
                       [(0,0),(2200,2300),(2000,3321)],[(0,0),(3000,11000)]):
            with self.assertRaises(ValueError):
                render_landmarks(self.x,points,self.rate)

    def test_external_estimate_must_match_with_a_unique_lag(self):
        y = self.x.copy()
        result = separated_witness(self.x,y,4700,4700,self.rate)
        self.assertEqual(result["method"],"stereo")
        self.assertIsNone(separated_witness(self.x,np.roll(y,100,axis=0),4700,4700,self.rate))
        self.assertIsNone(separated_witness(self.x,y[::-1],4700,4700,self.rate))
        self.assertIsNone(separated_witness(self.x,np.zeros_like(y),4700,4700,self.rate))
        repeated = np.tile(self.x[:240],(60,1))
        self.assertIsNone(separated_witness(repeated,repeated,4000,4000,self.rate))

    def test_two_disjoint_bands_require_identical_timing(self):
        for k in (0, 5600):
            result = spectral_witness(self.x, self.x, k, k, self.rate)
            self.assertEqual([r[0] for r in result["windows"]], [0, 0])
            self.assertEqual(len(result["bands"]), 2)
            bad = np.roll(self.x, 18, axis=0)
            self.assertIsNone(spectral_witness(self.x, bad, k, k, self.rate))
            self.assertIsNone(spectral_witness(self.x, self.x[::-1], k, k, self.rate))
            self.assertIsNone(spectral_witness(self.x, np.zeros_like(self.x), k, k, self.rate))
        periodic = np.tile(self.x[:200], (70, 1))
        self.assertIsNone(spectral_witness(periodic, periodic, 6400, 6400, self.rate))

    def test_short_intervals_can_use_several_joins_without_retrying_an_attack(self):
        for frames in (2629, 3300):
            y, joins = render_landmarks(self.x, [(0,0),(1806,frames)], self.rate)
            self.assertGreater(joins, 1)
            self.assertEqual(len(y), frames)
            np.testing.assert_array_equal(y[:432], self.x[:432])
            np.testing.assert_array_equal(y[-432:], self.x[1806-432:1806])
            self.assertTrue(np.all(np.isfinite(y)))
            self.assertLessEqual(float(np.max(abs(y))),float(np.max(abs(self.x[:1806]))))

    def test_identity_is_exact_and_source_unchanged(self):
        before = self.x.copy()
        y, count = render_landmarks(self.x, [(0,0),(9000,9000),(18000,18000)],self.rate)
        self.assertEqual(count,0)
        np.testing.assert_array_equal(y,self.x[:18000])
        np.testing.assert_array_equal(self.x,before)


if __name__ == "__main__":
    unittest.main()
