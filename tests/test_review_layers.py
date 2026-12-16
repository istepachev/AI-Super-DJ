import unittest

import numpy as np

from superdj.review_layers import lock_review_cell, review_layers, shift_review_band


class LayerReviewTest(unittest.TestCase):
    def test_large_move_leaves_no_copy_at_old_position(self):
        rng = np.random.default_rng(550)
        for rate in (44100, 48000):
            k, gap = rate//4, round(.117*rate)
            for d in (932, -1021, round(.025*rate), -round(.025*rate)):
                audio = np.zeros((rate//2, 2), dtype='float32')
                attack = rng.normal(0, .08, (310, 2))
                audio[k+d:k+d+310] = attack
                start, result, _ = lock_review_cell(audio, rate, k+d, k, k-gap, k+gap)
                expected = np.zeros_like(result)
                expected[k-start:k-start+310] = attack
                np.testing.assert_array_equal(result, expected)
                with self.assertRaises(ValueError):
                    lock_review_cell(audio, rate, k+d, k, k-2000, k+2000)

    def test_on_grid_hit_does_not_hide_delayed_louder_layer(self):
        for rate in (44100, 48000):
            rng = np.random.default_rng(rate)
            a, b = rate//4, rate//3
            src = np.zeros((rate, 2))
            deck = np.zeros_like(src)
            quiet = rng.normal(0, .018, (rate//50, 2))
            loud = rng.normal(0, .12, (rate//50, 2))
            for audio, start, delay in ((src, a, 282), (deck, b, 285)):
                audio[start:start+len(quiet)] += quiet
                audio[start+delay:start+delay+len(loud)] += loud
            rows = review_layers(src, deck, a, b, rate)
            self.assertTrue(any(abs(t['offset']) < 5 for t in rows))
            self.assertTrue(any(abs(t['offset']-285) < 5 for t in rows))
            self.assertFalse(review_layers(src, deck*0, a, b, rate))
            self.assertFalse(review_layers(src*0, deck, a, b, rate))
            self.assertFalse(review_layers(src, rng.normal(0, .05, deck.shape), a, b, rate))

    def test_waveform_subtraction_and_exact_readdition(self):
        rate = 44100
        t = np.arange(rate)/rate
        bass = .12*np.sin(2*np.pi*60*t)
        k = rate//2
        for offset, low, high, cutoff in ((-267, 300, None, k), (285, 1650, None, None),
                                          (-131, 220, 1520, None)):
            audio = np.column_stack((bass, bass)).astype('float32')
            signal = .08*np.sin(2*np.pi*(720 if high else 8000)*t[:200])
            audio[k+offset:k+offset+200] += np.column_stack((signal, -signal))
            original = audio.copy()
            y, start, layer = shift_review_band(audio, rate, k+offset, k, low=low,
                                                high=high, end_before=cutoff)
            fixed = audio.astype(float)
            fixed[start:start+len(layer)] -= layer
            if cutoff:
                self.assertEqual(start+len(layer), k)
            recovered = y.astype(float)-fixed
            moved = start-offset
            np.testing.assert_allclose(recovered[moved:moved+len(layer)], layer, atol=3e-8)
            self.assertGreater(np.linalg.norm(layer), .5)
            self.assertTrue(np.array_equal(audio, original))
            self.assertTrue(np.array_equal(y[:k-4000], original[:k-4000]))
            self.assertTrue(np.array_equal(y[k+4000:], original[k+4000:]))
            np.testing.assert_allclose(y.mean(axis=1), bass, atol=2e-6)

    def test_reject_unsafe_and_unverified_windows(self):
        x = np.zeros((22050, 2))
        with self.assertRaises(ValueError):
            review_layers(x, x, 0, 11025, 44100)
        for offset in (-1800, 0, 1800, 280):
            with self.assertRaises(ValueError):
                shift_review_band(x, 44100, 11025+offset, 11025, low=1600)
        with self.assertRaises(ValueError):
            shift_review_band(x, 44100, 11000, 11025, low=300, end_before=11025)
        x[10900] = np.nan
        with self.assertRaises(ValueError):
            review_layers(x, x, 11025, 11025, 44100)
