"""Numerical tests for cross-bar alignment. No media fixtures."""
from copy import deepcopy
import unittest

import numpy as np

from superdj.review_repeat_alignment import (
    _agreement, _scan, refine_repeated_attacks, verify_repeated_attacks,
)


class RepeatAlignment(unittest.TestCase):
    rate = 48000

    def fixture(self, shift=155, subdivision=1, *, consistent=True):
        rng = np.random.default_rng(829)
        t = 32 + subdivision
        rows = [dict(slot=n, guide=4000+4600*n, event=None) for n in range(7*16)]
        x = np.zeros((rows[-1]['guide']+4000, 2), np.float32)
        mask = rng.normal(size=(900, 2)).astype(np.float32)*.025
        for pos in range(subdivision, len(rows), 16):
            u = rows[pos]['guide']
            rows[pos].update(frame=u, event=dict(offset=0), reason="multiband")
            if pos == t:
                u += shift
            signal = mask if consistent else rng.normal(size=mask.shape)
            x[u:u+len(mask)] = signal
        observed = deepcopy(rows)
        observed[t]['event']['offset'] = shift
        observed[t]['frame'] += shift
        return t, rows, observed, x

    def run_trial(self, shift, subdivision):
        t, rows, observed, x = self.fixture(shift, subdivision)
        saved = deepcopy(rows)
        x.flags.writeable = False
        fixed = refine_repeated_attacks(x, x[1800:], rows, observed, self.rate, drum_start=1800)
        self.assertEqual(rows, saved)
        self.assertEqual([n for n, (a,b) in enumerate(zip(rows, fixed)) if a != b], [t])
        self.assertEqual(fixed[t]['frame'], rows[t]['guide']+shift)
        self.assertEqual(fixed[t]['event']['offset'], shift)
        votes = fixed[t]['event']['repeat_phase']['vote']
        a, b = [{z['peer']//16 for z in votes[s]} for s in ('training', 'validation')]
        self.assertTrue(a.isdisjoint(b))
        self.assertNotIn(t//16, a | b)
        self.assertEqual(len(a | b), 6)
        self.assertEqual(refine_repeated_attacks(x, x, fixed, observed, self.rate), fixed)
        return t, fixed, x

    def test_first_quarter_late(self):
        self.run_trial(155, 1)

    def test_half_early(self):
        self.run_trial(-231, 2)

    def test_last_quarter_small_shift(self):
        self.run_trial(35, 3)

    def test_no_mutation_of_main_beat(self):
        _, rows, obs, x = self.fixture(120, 0)
        self.assertEqual(refine_repeated_attacks(x, x, rows, obs, self.rate), rows)

    def test_missing_or_clipped_never_becomes_a_hit(self):
        for change in (dict(event=None, frame=None), dict(clipped={'offset': 4})):
            t, rows, obs, x = self.fixture()
            rows[t].update(change)
            self.assertEqual(refine_repeated_attacks(x, x, rows, obs, self.rate), rows)

    def test_no_recurring_stereo_evidence(self):
        _, rows, obs, x = self.fixture(consistent=False)
        self.assertEqual(refine_repeated_attacks(x, x, rows, obs, self.rate), rows)
        x.fill(0)
        self.assertEqual(refine_repeated_attacks(x, x, rows, obs, self.rate), rows)

    def test_independent_track_cannot_impose_its_own_lag(self):
        t, rows, obs, x = self.fixture()
        obs[t]['event']['offset'] = -123
        obs[t]['frame'] = obs[t]['guide']-123
        self.assertEqual(refine_repeated_attacks(x, x, rows, obs, self.rate), rows)

    def test_bars_vote_separately_and_can_veto(self):
        hits = [dict(peer=n*16+1, lag=100 if n%2 else -103, score=.94) for n in range(8)]
        self.assertIsNone(_agreement(hits, self.rate))
        same_bar = [dict(peer=n, lag=100, score=.85) for n in range(0, 32, 4)]
        self.assertIsNone(_agreement(same_bar, self.rate))

    def test_normalized_scan_matches_direct_dot_products(self):
        z = np.random.default_rng(313).normal(size=(4, 3000, 2))
        out = _scan(z, self.rate, -.004, .012)
        for i, (lag, peak, gap) in enumerate(out):
            ref = z[i+1,1308:2076]
            scan = z[0,828:2556]
            value = np.array([np.sum(ref*scan[n:n+len(ref)]) /
                              (np.linalg.norm(ref)*np.linalg.norm(scan[n:n+len(ref)]))
                              for n in range(961)])
            self.assertEqual(lag, value.argmax()-480)
            self.assertAlmostEqual(peak, max(value), places=10)
            self.assertAlmostEqual(peak-gap, max(value[abs(np.arange(961)-480-lag)>48]), places=10)

    def test_certificate_fails_on_unchanged_or_swapped_audio(self):
        t, fixed, x = self.run_trial(155, 1)
        rows = [dict(grid=r['guide'], evidence=r.get('event')) for r in fixed]
        corrected = x.copy()
        pos = rows[t]['grid']
        corrected[pos:pos+1600] = x[pos+155:pos+1755]
        ok = verify_repeated_attacks(x, corrected, rows, self.rate)
        self.assertEqual([(r['before'],r['after'])for r in ok], [(155,0)])
        for a,b in ((x,x), (corrected,x)):
            with self.assertRaises(ValueError):
                verify_repeated_attacks(a, b, rows, self.rate)
        v = rows[t]['evidence']['repeat_phase']['vote']
        v['validation'][0] = v['training'][0]
        with self.assertRaises(ValueError):
            verify_repeated_attacks(x, corrected, rows, self.rate)

    def test_bad_grid_invalidates_analysis(self):
        t, rows, obs, x = self.fixture()
        for a, b in ((rows, obs[:-4]), ([],[])):
            with self.assertRaises(ValueError):
                refine_repeated_attacks(x, x, a, b, self.rate)
        obs[t]['frame'] += 1
        with self.assertRaises(ValueError):
            refine_repeated_attacks(x, x, rows, obs, self.rate)
        x[0,0] = np.nan
        with self.assertRaises(ValueError):
            refine_repeated_attacks(x, x, rows, rows, self.rate)
