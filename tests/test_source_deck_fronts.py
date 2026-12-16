"""Known event coordinates. These tests use no recordings or runtime paths."""
import unittest

import numpy as np

from superdj.source_deck_fronts import align_review_deck, measure_deck_fronts, paired_fronts


def sequence(rate, offsets, reverse=False):
    """Same attacks under two different nonuniform tempo maps."""
    rng = np.random.default_rng(42)
    n = len(offsets)
    source = np.zeros((rate*(n+1)//2, 2), dtype=np.float32)
    output = np.zeros_like(source)
    native = np.rint(rate*(.12+np.arange(n)*.44)).astype(int)
    steps = np.linspace(.46, .39, n)
    if reverse:
        steps = steps[::-1]
    clock = np.rint(rate*(.1+np.cumsum(steps)-steps[0])).astype(int)
    for i, (s, t, offset) in enumerate(zip(native, clock, offsets)):
        pulse = rng.choice([-.16, .16], size=round(.018*rate))
        # Include low-level side-only attacks that disappear in the mono sum.
        stereo = np.column_stack((pulse, pulse * (-1 if i % 2 else .8)))
        stereo *= .02 if i % 2 else 1.
        source[s:s+len(pulse)] = stereo
        start = t+offset
        output[start:start+len(pulse)] = stereo
    return source, output, native, clock


class FrontTests(unittest.TestCase):
    def test_accelerating_and_decelerating_stereo(self):
        for rate in (44100, 48000):
            for reverse in (False, True):
                offsets = [287, -106, 1, 0, -7, 73, 350, -381]
                source, deck, src, dst = sequence(rate, offsets, reverse)
                rows = measure_deck_fronts(source, deck, src, dst, rate)
                self.assertEqual([r['offset'] for r in rows], offsets)
                self.assertEqual([r['source_front'] for r in rows], list(src))

    def test_missing_and_cropped_are_never_perfect(self):
        source, deck, src, dst = sequence(44100, [0, 0, 0])
        dst[0] = 0
        deck[dst[1]:dst[1]+900] = 0
        rows = measure_deck_fronts(source, deck, src, dst, 44100)
        paired = paired_fronts(rows, rows)
        self.assertEqual([p['a_minus_b'] for p in paired], [None, None, 0])
        self.assertEqual(rows[0]['method'], 'insufficient_context')

    def test_same_clock_is_not_evidence(self):
        source, deck, src, dst = sequence(44100, [123])
        deck[:] = np.random.default_rng(255).normal(0, .01, deck.shape)
        self.assertIsNone(measure_deck_fronts(source, deck, src, dst, 44100)[0]['offset'])

    def test_separate_competing_percussion(self):
        source, deck, src, dst = sequence(44100, [250])
        r = measure_deck_fronts(source, deck, src, dst, 44100, {0: int(dst[0])+4})[0]
        self.assertEqual((r['offset'], r['competing_offset']), (4, 250))

    def test_inconsistent_clocks(self):
        source, deck, src, dst = sequence(44100, [0, 0])
        a = measure_deck_fronts(source, deck, src, dst, 44100)
        b = [dict(p) for p in a]
        b[-1]['target'] += 1
        with self.assertRaises(ValueError):
            paired_fronts(a, b)
        with self.assertRaises(ValueError):
            measure_deck_fronts(source, deck, src, dst[::-1], 44100)
        with self.assertRaises(ValueError):
            measure_deck_fronts(source, deck, src[:-1], dst, 44100)

    def test_masked_repeat_uses_other_bars(self):
        sr = 44100
        rng = np.random.default_rng(16)
        n = 16
        src = np.arange(5000, 5000+n*6000, 6000)
        dst = src+500
        a = np.zeros((n*6000+6000, 2), dtype=np.float32)
        b = a.copy()
        sample = rng.choice([-.065, .065], size=(820, 2))
        for i, (s, t) in enumerate(zip(src, dst)):
            a[s:s+820] += sample
            if i == 6:
                a[s-1700:s+1700] += rng.normal(0, .04, (3400, 2))
            b[t-1700+119:t+1700+119] = a[s-1700:s+1700]
        rows = measure_deck_fronts(a, b, src, dst, sr)
        self.assertEqual(rows[6]['method'], 'recurring')
        self.assertEqual(rows[6]['offset'], 119)

    def test_precursor_is_not_the_recurring_edge(self):
        sr = 44100
        rng = np.random.default_rng(128)
        src = np.arange(5000, 5000+16*6000, 6000)
        dst = src+500
        a = np.zeros((16*6000+6000, 2), dtype=np.float32)
        b = a.copy()
        sample = rng.choice([-.16, .16], size=(820, 2))
        for i, (s, t) in enumerate(zip(src, dst)):
            a[s:s+820] += sample
            if i == 5:
                a[s-56:s] = rng.choice([-.075, .075], size=(56, 2))
            b[t-1600+302:t+1600+302] = a[s-1600:s+1600]
        row = measure_deck_fronts(a, b, src, dst, sr)[5]
        self.assertEqual(row['method'], 'recurring_after_precursor')
        self.assertEqual(row['offset'], 302)
        self.assertEqual(row['precursor_offset'], 246)
        self.assertEqual(row['source_front'], src[5])

    def test_duplicated_attacks_cannot_resolve_a_unique_match(self):
        a, b, src, dst = sequence(44100, [-380])
        t = dst[0]
        b[t+380:t+380+600] = b[t-380:t-380+600].copy()
        self.assertIsNone(measure_deck_fronts(a, b, src, dst, 44100)[0]['offset'])

    def test_no_loss_of_slots_and_subsample_rounding_is_rejected(self):
        src, deck, s, t = sequence(44100, [0, 1])
        with self.assertRaises(ValueError):
            measure_deck_fronts(src, deck, s, t+.25, 44100)
        with self.assertRaises(ValueError):
            measure_deck_fronts(src, deck, s, t, 44100, {0: int(t[0])+800})
        rows = measure_deck_fronts(src, deck, s, t, 44100)
        with self.assertRaises(ValueError):
            paired_fronts(rows, rows[:-1])

    def test_neighbourhood_and_sign(self):
        rate = 44100
        source, deck, src, dst = sequence(rate, [287, -106, 0])
        before = deck.copy()
        rows = measure_deck_fronts(source, deck, src, dst, rate)

        def misplaced(x, sr, anchors, **kwargs):
            return x, []

        with self.assertRaises(ValueError):
            align_review_deck(deck, rows, rate, misplaced)

        def translate(x, sr, anchors, **kwargs):
            for s, t in anchors:
                x[t-500:t+1400] = x[s-500:s+1400].copy()
            return x, []

        y, _ = align_review_deck(deck, rows, rate, translate)
        self.assertTrue(np.array_equal(before, deck))
        after = measure_deck_fronts(source, y, src, dst, rate)
        self.assertEqual([r['offset'] for r in after], [0, 0, 0])
        self.assertEqual([p['a_minus_b'] for p in paired_fronts(rows, after)], [287, -106, 0])


if __name__ == '__main__':
    unittest.main()
