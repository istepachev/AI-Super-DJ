"""Numerical fixtures for the short-time verifier. No recorded audio needed."""
import unittest

import numpy as np

from superdj.review_residual import recover_short_rises, _echo_proof


class ShortRises(unittest.TestCase):
    def setUp(self):
        self.rate = 48000
        self.rng = np.random.default_rng(87)
        self.grid = list(range(9200, 41200, 8000))
        self.x = np.zeros((43200,2),dtype=np.float32)
        self.rows = [dict(slot=i,guide=t,event=None,reason="no_verified_rise")
                     for i,t in enumerate(self.grid)]

    def test_short_burst_late_then_early(self):
        for i,shift in ((0,2468),(2,-2200)):
            frame = self.grid[i]+shift
            self.x[frame:frame+384] = self.rng.normal(0,.09,(384,2))
        results = recover_short_rises(self.x,self.x[900:],self.rows,self.rate,drum_start=900)
        self.assertEqual([r["slot"] for r in results if r.get("event")],[0,2])
        self.assertLess(abs(results[0]["event"]["offset"]-2468),5)
        self.assertLess(abs(results[2]["event"]["offset"]+2200),5)
        self.assertTrue(all(r["event"] is None for r in self.rows))
        self.assertFalse(any(r["event"] for r in recover_short_rises(
            self.x,np.roll(self.x,240,axis=0),self.rows,self.rate)))

    def test_close_landmarks_require_a_coherent_middle_and_two_guards(self):
        from superdj.review_stretch import render_landmarks, verify_landmarks
        sr = self.rate
        guard = 864
        n, goal = 3680, 6950
        frames = [(0,0),(n,goal)]
        empty = np.zeros((n,2),np.float32)
        noise = self.rng.normal(0,.03,empty.shape).astype(np.float32)
        for x in (empty,noise):
            with self.assertRaises(ValueError):
                render_landmarks(x,frames,sr,allow_sustain=True)
        # A deterministic numerical test signal, with non-repeating guards.
        x = noise.copy()
        p = np.arange(n-guard*2)[:,None]
        x[guard:-guard] = .06*np.cos(2*np.pi*p/1090+np.array([.0,.3]))
        with self.assertRaises(ValueError):
            render_landmarks(x,frames,sr)
        result,k = render_landmarks(x,frames,sr,allow_sustain=True)
        self.assertEqual(k,3)
        np.testing.assert_array_equal(result[:guard],x[:guard])
        np.testing.assert_array_equal(result[-guard:],x[-guard:])
        self.assertEqual(verify_landmarks(x,result,[(0,0)],sr),[0])
        # A true attack or loss of one channel must prevent repetition.
        x[guard+380:guard+510] = noise[:130]
        with self.assertRaises(ValueError):
            render_landmarks(x,frames,sr,allow_sustain=True)
        with self.assertRaises(ValueError):
            render_landmarks(x,[(0,0),(n,n*2+1)],sr,allow_sustain=True)

    def test_staggered_overlap_preserves_exact_length_and_rejects_one_sided_fit(self):
        from superdj.review_stretch import render_landmarks, _sustain_plan
        rate, guard = 48000, 864
        n, stop = 3460, 6580
        # The only feasible uniform step is 780. This is near a quarter
        # cycle out of phase. Three 720 and one 960 sample steps fit.
        p = np.arange(n-2*guard)[:, None]
        x = self.rng.normal(0, .03, (n, 2)).astype(np.float32)
        x[guard:-guard] = .08*np.cos(2*np.pi*p/240+np.array([.0, .6]))
        original = x.copy()
        plan, head, width = _sustain_plan(x, stop, rate)
        self.assertEqual(head, guard)
        self.assertEqual(sorted(b-a for _, a, b, _ in plan), [720, 720, 720, 960])
        self.assertTrue(all(v[0]+width <= w[0] for v, w in zip(plan, plan[1:])))
        frames = [(0, 0), (n, stop)]
        y, joins = render_landmarks(x, frames, rate, allow_sustain=True)
        self.assertEqual(joins, 4)
        self.assertEqual(y.shape, (stop, 2))
        np.testing.assert_array_equal(x, original)
        np.testing.assert_array_equal(y[:guard], x[:guard])
        np.testing.assert_array_equal(y[-guard:], x[-guard:])
        expected = .08*np.cos(2*np.pi*np.arange(stop-2*guard)[:, None]/240+np.array([.0, .6]))
        np.testing.assert_allclose(y[guard:-guard], expected, atol=1e-7)
        x[guard:-guard, 1] = 0
        with self.assertRaises(ValueError):
            render_landmarks(x, frames, rate, allow_sustain=True)

    def test_inspect_sustains_before_any_bridge(self):
        from unittest.mock import patch
        from superdj.review_stretch import render_landmarks, preflight_sustains
        n = 3460
        points = [(0, 0), (4000, 4000), (4000+n, 4000+6580)]
        x = np.zeros((4000+n, 2), np.float32)
        with patch("superdj.review_stretch._bridge") as bridge:
            with self.assertRaisesRegex(ValueError, "Landmarks 1 to 2"):
                render_landmarks(x, points, 48000, allow_sustain=True)
            bridge.assert_not_called()
            x[4000:] = .07*np.cos(2*np.pi*np.arange(n)[:, None]/240)
            result = preflight_sustains(x, points, 48000, allow_sustain=True)
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0]["left"], 1)
            self.assertEqual(sum(result[0]["shifts"]), 3120)
            self.assertGreater(result[0]["merit"], .99)
            bridge.assert_not_called()

    def test_echo_uses_only_real_references(self):
        patch = self.rng.normal(0,.1,(800,2))
        for i in (0,1,2):
            t = self.grid[i]
            self.x[t:t+len(patch)] = patch/(1+i)
            if i != 2:
                self.rows[i].update(frame=t,event={"offset":0},reason="multiband")
        proof = _echo_proof(self.x,self.x,self.grid[2],self.rate,self.rows[:2],0)
        self.assertEqual([r['peer'] for r in proof],[0,1])
        wrong = self.x.copy()
        wrong[self.grid[2]:] = 0
        self.assertFalse(_echo_proof(self.x,wrong,self.grid[2],self.rate,self.rows[:2],0))
        self.rows[0]["reason"]="short_repeat"
        proof = _echo_proof(self.x,self.x,self.grid[2],self.rate,self.rows[:2],0)
        self.assertEqual([r["peer"] for r in proof],[1])

    def test_preserves_accepted_and_rejects_silence_and_steady_tones(self):
        self.rows[0].update(event={"offset":132},frame=self.grid[0]+132,reason="recurrent")
        for data in (self.x, self.rng.normal(0,.025,self.x.shape),
                     np.tile(.07*np.sin(.025*np.arange(len(self.x)))[:,None],(1,2))):
            results = recover_short_rises(data,data,self.rows,self.rate)
            self.assertEqual(results,self.rows)
        with self.assertRaises(ValueError):
            recover_short_rises(data,data,self.rows[:2],self.rate)
        with self.assertRaises(ValueError):
            recover_short_rises(data,data,self.rows,self.rate,drum_start=4)


if __name__ == "__main__":
    unittest.main()
