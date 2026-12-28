"""Check phase decisions with measured-lag tables and numeric test matrices."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from superdj.review_consistency import (
    _first_pair, _vote, check_clipped_start, keep_leading_hits, stabilize_hits,
)
from superdj.review_sweep_phase import _agreement, refine_sweep_phase


class PhaseTests(unittest.TestCase):
    rate = 48000

    @staticmethod
    def scores(lag):
        return np.tile([lag, .94, .25, 9.], (16, 3, 1)).astype(float)

    def test_sign_and_peer_selection(self):
        for delta in (95, -88, 7):
            a, b = self.scores(delta), self.scores(delta + 1)
            result = _agreement(a, b, list(range(0, 64, 4)), self.rate)
            self.assertEqual(result["shift"], -delta)
            self.assertEqual(len(result["peers"]), 16)

    def test_wrong_pitch_cycle_and_conflicting_layer(self):
        a = self.scores(30)
        ix = list(range(0, 64, 4))
        self.assertIsNone(_agreement(a, self.scores(-30), ix, self.rate))
        self.assertIsNone(_agreement(a, a, list(range(16)), self.rate))
        far = self.scores(180)
        self.assertIsNone(_agreement(far, far, ix, self.rate))
        a[:, 1, 0] = 55
        self.assertIsNone(_agreement(a, a, ix, self.rate))

    def test_split_family_and_ambiguous_sustain(self):
        a = self.scores(60)
        ix = list(range(0, 64, 4))
        a[8:, :, 0] = -60
        self.assertIsNone(_agreement(a, a, ix, self.rate))
        a = self.scores(0)
        a[:, :, 2] = .03
        self.assertIsNone(_agreement(a, a, ix, self.rate))

    @staticmethod
    def rows(n, step=4800):
        return [dict(guide=i*step, slot=i, event=None, reason="boundary") for i in range(n)]

    def test_rests_and_bounds(self):
        rows = self.rows(4)
        x = np.zeros((24000, 2))
        self.assertEqual(refine_sweep_phase(x, x, rows, self.rate), rows)
        self.assertIsNone(check_clipped_start(x, x, rows, self.rate))
        rows[2].update(frame=9610, event={"method":"sweep", "offset":12})
        with self.assertRaises(ValueError):
            refine_sweep_phase(x, x, rows, self.rate)
        with self.assertRaises(ValueError):
            refine_sweep_phase(x, x, rows, self.rate, drum_start=-2)

    def test_no_modification_of_unrelated_or_uncertain_hits(self):
        rows = self.rows(64, 1600)
        for t in range(4, len(rows), 4):
            rows[t].update(frame=rows[t]["guide"], reason="sweep",
                           event={"method":"sweep","offset":0})
        rows[13].update(frame=20800, reason="multiband", event={"method":"multiband","offset":0})
        orig = deepcopy(rows)
        x = np.zeros((106000, 2))
        with patch("superdj.review_sweep_phase._matches", side_effect=
                   lambda data, rate: self.scores(-28)[:len(data)-1]):
            out = refine_sweep_phase(x, x, rows, 16000)
            again = refine_sweep_phase(x, x, out, 16000)
        self.assertEqual(orig, rows)
        self.assertEqual(out, again)
        self.assertEqual(out[13], orig[13])
        self.assertEqual(out[0], orig[0])
        self.assertEqual(out[4]["frame"], orig[4]["frame"]+28)
        self.assertNotIn(8, out[4]["event"]["phase"]["peers"])

    @staticmethod
    def edges(i, strength=35, bands=3):
        return dict(guide=i*4800, candidates=[dict(bands=bands, strength=strength,
                    rise_db=19, level_db=-24, offset=-130)])

    def test_single_click_cannot_take_over(self):
        hit = self.edges(0)
        self.assertIsNone(_first_pair(hit,self.edges(0, bands=2),160,48000))
        self.assertIsNone(_first_pair(hit,hit,-160,48000))
        self.assertIsNone(_first_pair(hit,hit,600,48000))
        rows = self.rows(16)
        rows[0].update(event={"method":"recurrent", "offset":160},frame=160)
        x = np.zeros((100000, 2))
        source = [self.edges(i) for i in range(16)]
        self.assertEqual(keep_leading_hits(x,x,source,source,rows,48000),rows)

    def test_same_gap_multiple_bars_both_layers(self):
        rows = self.rows(64)
        for i in range(0, 64, 4):
            rows[i].update(event={"method":"recurrent","offset":160},frame=rows[i]["guide"]+160)
        source = [self.edges(i) for i in range(64)]
        x = np.zeros((320000,2))
        with patch("superdj.review_consistency.support", return_value=[{}, {}, {}]):
            new = keep_leading_hits(x,x,source,source,rows,48000)
        self.assertEqual(new[4]["frame"],rows[4]["guide"]-130)
        self.assertEqual(new[4]["event"]["previous"],rows[4]["event"])
        self.assertEqual(new[0],rows[0])
        self.assertEqual(new[9],rows[9])
        with patch("superdj.review_consistency.support", return_value=[{}, {}]):
            self.assertEqual(keep_leading_hits(x,x,source,source,rows,48000),rows)

    def test_cut_does_not_imply_zero(self):
        hits = [dict(slot=i*4, band=460, shift=15+i%3, score=.8)for i in range(12)]
        self.assertEqual(_vote(hits, 48000)["offset"], 16)
        self.assertIsNone(_vote(hits[:8],48000))
        self.assertIsNone(_vote(hits+[dict(a,shift=110) for a in hits],48000))

    def test_head_weak_repeat_needs_a_second_band(self):
        hits = [dict(slot=i*16, band=460, shift=11, score=.73) for i in range(3)]
        self.assertIsNone(_vote(hits,48000))
        extra = [dict(m,band=2200) for m in hits]
        self.assertEqual(_vote(hits+extra,48000)["offset"],11)

    def test_no_negative_sample_is_created(self):
        x = np.zeros((24000,2))
        rows = self.rows(4)
        with patch("superdj.review_consistency.check_clipped_start",
                   return_value=dict(offset=-1,method="clipped_repeat")):
            result = stabilize_hits(x,x,rows,rows,rows,48000)
        self.assertIsNone(result[0]["event"])
        self.assertNotIn("frame",result[0])
        self.assertEqual(result[0]["clipped"]["offset"],-1)
        self.assertNotIn("clipped",rows[0])
