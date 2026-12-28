"""Regression tests with numerical arrays only."""
from copy import deepcopy
import unittest

import numpy as np

from superdj.review_fading import recover_fading_repeats


class FadingRepeats(unittest.TestCase):
    def setUp(self):
        self.rate = 48000
        self.rng = np.random.default_rng(1093)
        self.rows = [dict(slot=i, guide=10000+8000*i, reason="no_verified_rise",
                          event=None) for i in range(8)]
        self.x = self.rng.normal(0, 1.e-6, (74000, 2)).astype(np.float32)
        self.template = self.rng.normal(0, .09, (810, 2))
        for t, shift, scale in [(0, -110, 1.), (2, 590, .30), (4, -929, .08)]:
            cell = self.rows[t]
            frame = cell["guide"]+shift
            self.x[frame:frame+len(self.template)] += scale*self.template
            if t == 4:
                self.onset = frame
            else:
                cell.update(event={"offset": shift}, frame=frame, reason="multiband")

    def check_result(self, source=None, drums=None, rows=None):
        if source is None:
            source = self.x
        if drums is None:
            drums = source[700:] * .70
        if rows is None:
            rows = self.rows
        return recover_fading_repeats(source, drums, rows, self.rate, drum_start=700)

    def test_third_copy_has_its_own_measured_offset(self):
        baseline = deepcopy(self.rows)
        output = self.check_result()
        self.assertEqual(baseline, self.rows)
        self.assertEqual([i for i in range(8) if baseline[i] != output[i]], [4])
        item = output[4]
        self.assertEqual(item['reason'], 'fading_repeat')
        self.assertLessEqual(abs(item["frame"] - self.onset), 48)
        self.assertEqual([s["peer"] for s in item["event"]["proof"]], [0,2])
        for delta in (-530, 1024):
            rows = deepcopy(self.rows)
            rows[4]["guide"] += delta
            new = self.check_result(rows=rows)
            self.assertEqual(new[4]['frame'], item['frame'])
        self.assertEqual(self.check_result(rows=output), output)

    def test_silence_unrelated_and_sustained_energy(self):
        for replacement in (np.zeros((810, 2)), .01*self.template,
                            self.rng.normal(0,.008,(810,2)),
                            np.full((810, 2), .004)):
            x = self.x.copy()
            x[self.onset:self.onset+810] = replacement
            self.assertEqual(self.check_result(source=x), self.rows)
        x = self.x.copy()
        x[self.onset-1920:self.onset+2160] = self.rng.normal(0,.04,(4080,2))
        self.assertEqual(self.check_result(source=x), self.rows)

    def test_needs_both_references_and_independent_timing(self):
        for n in (0,2):
            rows = deepcopy(self.rows)
            rows[n]["event"] = None
            self.assertEqual(self.check_result(rows=rows), rows)
            rows[n]["reason"] = "fading_repeat"
            rows[n]["event"] = {"offset": 0}
            self.assertEqual(self.check_result(rows=rows), rows)
        x = self.x.copy()
        x[self.onset:self.onset+810] = 0
        self.assertEqual(self.check_result(drums=x[700:]), self.rows)
        self.assertEqual(self.check_result(source=x, drums=self.x[700:]), self.rows)
        x = self.x.copy()
        x[self.onset-1000:self.onset+1700] = np.roll(
            x[self.onset-1000:self.onset+1700], 120, axis=0)
        self.assertEqual(self.check_result(drums=x[700:]), self.rows)

    def test_rising_or_ambiguous_copies_stay_open(self):
        x = self.x.copy()
        x[self.onset:self.onset+810] = self.template
        self.assertEqual(self.check_result(source=x), self.rows)
        x[self.onset:self.onset+810] = .08*self.template
        x[self.onset+1800:self.onset+2610] = .08*self.template
        self.assertEqual(self.check_result(source=x), self.rows)

    def test_bad_time_base_and_bad_pcm(self):
        with self.assertRaises(ValueError):
            self.check_result(drums=self.x)
        rows = deepcopy(self.rows)
        rows[3]["guide"] = rows[2]["guide"]
        with self.assertRaises(ValueError):
            self.check_result(rows=rows)
        bad = self.x.copy()
        bad[-1,0] = np.inf
        with self.assertRaises(ValueError):
            self.check_result(source=bad)
