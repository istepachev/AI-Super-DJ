import unittest
import numpy as np

from superdj.percussion_grid import (
    sixteenths, measure_cells, select_fronts, quantize_copy, check_transport, low_pulses,
    straightened_review,
)
from superdj.sample_locked_deck import locate_preserved_attack


class PercussionGridTest(unittest.TestCase):
    rate = 24000

    def setUp(self):
        self.t = sixteenths([4800, 16801, 28907])
        self.z = np.zeros((34000, 2), dtype=np.float32)
        self.x = self.z.copy()

    def test_nonconstant_tempo(self):
        self.assertEqual(self.t.tolist(), [4800, 7800, 10800, 13801, 16801, 19828, 22854, 25880, 28907])
        for q in ([0, 0], [0, 3], [1, 7, 4], [0., 8.]):
            with self.assertRaises(ValueError):
                sixteenths(q)

    def test_isolated_hits_and_silent_guard(self):
        rng = np.random.default_rng(57)
        offsets = {1: -113, 2: 460, 3: -142, 4: 0, 6: 322, 7: -60}
        for i, off in offsets.items():
            a, b = self.t[i]+23, self.t[i]+off
            pulse = rng.normal(0, .09, (460, 2))
            self.z[a:a+460] = pulse
            self.x[b:b+460] = pulse
        rows = measure_cells(self.z, self.x, self.t, self.t, self.rate)
        self.assertEqual([r["slot"] for r in rows if r["chosen"]], list(offsets))
        old = [dict(offset=None, target=int(t)) for t in self.t[:-1:4]]
        found = select_fronts(rows, {}, self.rate, quarters=old, grid={}, eighths=old)
        for i, off in offsets.items():
            self.assertLessEqual(abs(found[i]["anchor"]["offset"]-off), 6)
        y, _ = quantize_copy(self.x, found, int(self.t[-1]), self.rate)
        self.assertEqual(check_transport(self.x, y, found, self.rate), dict.fromkeys(offsets, 0))
        y[self.t[2], 1] += .1
        with self.assertRaises(ValueError):
            check_transport(self.x, y, found, self.rate)

    def test_reject_tones_and_unrelated_noise(self):
        t = np.arange(len(self.x))/self.rate
        self.z[:] = .08*np.sin(2*np.pi*95*t[:, None])
        rows = measure_cells(self.z, self.z, self.t, self.t, self.rate)
        self.assertFalse(any(r["chosen"] for r in rows))
        self.assertFalse(low_pulses(self.z, self.z, rows, self.rate))
        rng = np.random.default_rng(7)
        for x in (self.z, self.x):
            x[:] = 0.
            x[7850:8250] = rng.normal(0, .1, (400, 2))
        rows = measure_cells(self.z, self.x, self.t, self.t, self.rate)
        self.assertIsNone(rows[1]["chosen"])

    def test_empty_second_deck_and_no_pre_roll(self):
        t = self.t-self.t[0]
        q = [dict(offset=None, target=int(k)) for k in t[:-1:4]]
        before = dict(quarters=q, grid={}, eighths=q)
        y, rows, joins = straightened_review(self.z, self.x, self.t, t[::4], self.rate, before)
        self.assertEqual(rows[0]["status"], "boundary")
        self.assertFalse(any(r["anchor"] for r in rows))
        self.assertEqual(joins, [])
        self.assertTrue(np.array_equal(self.x, y))

    def test_quarter_identity_and_absolute_position(self):
        rows = measure_cells(self.z, self.x, self.t, self.t, self.rate)
        old = [dict(offset=0, target=int(t), method="bright", source_front=int(t)+21)
               for t in self.t[:-1:4]]
        rows[0]["chosen"] = dict(offset=90, method="mid", native_offset=34)
        grid = {2: dict(target=10804, offset=-234, source_front=10809, method="repeat")}
        rows = select_fronts(rows, {}, self.rate, quarters=old, grid=grid,
                             eighths=[dict(offset=None)]*2)
        self.assertEqual(rows[0]["anchor"]["offset"], 0)
        self.assertEqual(rows[2]["anchor"]["offset"], -230)
        self.assertIsNone(rows[3]["anchor"])

    def test_soft_kick_requires_other_bars(self):
        rate = self.rate
        x = np.zeros((rate*9, 2))
        rows = []
        t = np.arange(round(.09*rate))/rate
        sweep = np.sin(2*np.pi*(185*t-1040*t*t))*.2*np.minimum(t/.016, 1.)
        for i in range(4):
            k = rate//2+2*i*rate
            x[k:k+len(t)] = sweep[:, None]
            rows.append(dict(slot=i*16, native=k, target=k))
        self.assertFalse(low_pulses(x, x, rows[:3], rate))
        hits = low_pulses(x, x, rows, rate)
        self.assertEqual(len(hits), 4)
        self.assertEqual(hits[0]["supporting_bars"], 3)
        self.assertGreater(hits[0]["offset"], 0)
        self.assertFalse(low_pulses(x, np.zeros_like(x), rows, rate))

    def test_return_join_does_not_repeat_a_stationary_neighbour(self):
        deck = self.x.copy()
        rng = np.random.default_rng(36)
        rows = [dict(slot=i, target=int(k), anchor=None, events=[])
                for i, k in enumerate(self.t[:-1])]
        a, b = self.t[2:4]
        first, second = a+887, b-710
        for pos in (first, second):
            deck[pos-100:pos+100] = rng.normal(0, .035, (200, 2))
        rows[2]["events"] = [dict(offset=887)]
        rows[3]["anchor"] = dict(offset=-710, native_offset=-15)
        after, _ = quantize_copy(deck, rows, int(self.t[-1]), self.rate)
        ref = deck[first-72:first+72]
        self.assertEqual(locate_preserved_attack(after, ref, first, 1800), first)
        self.assertTrue(np.array_equal(after[b-100:b+100], deck[second-100:second+100]))
