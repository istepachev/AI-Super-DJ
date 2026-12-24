"""Numerical regression tests for neighbouring rises, guards and rests."""
import unittest

import numpy as np

from superdj.review_companions import nearby_fronts


class TestCompanions(unittest.TestCase):
    def test_two_rises_and_rests(self):
        rate, frame = 48000, 8000
        rng = np.random.default_rng(507)
        raw = np.zeros((18000, 2), dtype=np.float32)
        raw[frame:frame+130] = rng.normal(0,.09,(130,2))
        self.assertEqual(nearby_fronts(raw, raw, frame, rate), [])
        for off in (-334,410):
            raw[frame+off:frame+off+133] = rng.normal(0,.08,(133,2))
        copy = raw.copy()
        results = nearby_fronts(raw,raw[300:],frame,rate,drum_start=300)
        self.assertEqual(len(results), 2)
        self.assertTrue(np.array_equal(raw,copy))
        for row, k in zip(results,(-334,410)):
            self.assertLess(abs(row["offset"]-k),20)
            self.assertEqual(frame+row["offset"], row["frame"])
        self.assertEqual(nearby_fronts(raw,0*raw,frame,rate), [])
        self.assertEqual(nearby_fronts(0*raw,raw,frame,rate), [])

    def test_flat_noise_single_impulse_and_stationary_tone(self):
        rate, frame = 48000, 9000
        rng = np.random.default_rng(602)
        for data in (rng.normal(0,.025,(18000,2)), np.zeros((18000,2)),
                     np.tile(np.sin(.018*np.arange(18000))[:,None]*.06,(1,2))):
            data[frame-395] = .65
            self.assertEqual(nearby_fronts(data,data,frame,rate), [])

    def test_boundary_and_invalid_audio(self):
        x = np.zeros((20000,2),dtype=np.float32)
        self.assertEqual([], nearby_fronts(x,x,3,48000))
        self.assertEqual([], nearby_fronts(x,x,10000,48000))
        x[10000,0] = np.nan
        with self.assertRaises(ValueError):
            nearby_fronts(x,x,10000,48000)
        with self.assertRaises(ValueError):
            nearby_fronts(x[:,0],x,10000,48000)
        with self.assertRaises(ValueError):
            nearby_fronts(x,x,10000,48000,drum_start=-1)

if __name__ == "__main__":
    unittest.main()
