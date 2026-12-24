"""Held-out recognition of repeated, masked transients. Numerical fixtures only."""
import unittest

import numpy as np

from superdj.review_families import recover_families, _coherent


class TestRepeatedTransients(unittest.TestCase):
    rate = 24000

    def setUp(self):
        self.rng = np.random.default_rng(171)
        self.q = np.arange(4200, 4200+3000*80, 3000)
        self.data = np.zeros((int(self.q[-1])+4100,2), dtype=np.float32)
        self.blank = [dict(slot=i,guide=int(t),event=None,reason="unobserved")
                      for i,t in enumerate(self.q)]

    def detect(self, a, b, start=0):
        return recover_families(a,b,self.blank,self.rate,drum_start=start)

    def test_shifted_family_can_be_found_only_at_real_repetitions(self):
        burst = self.rng.normal(0,.035,(450,2))
        truth = {1:611, 17:648, 33:709, 65:687}
        for i,shift in truth.items():
            at=self.q[i]+shift
            self.data[at:at+len(burst)] = burst
        raw = self.data+self.rng.normal(0,.011,self.data.shape)
        seen=self.detect(raw,self.data[350:],350)
        self.assertEqual([r["slot"] for r in seen if r["event"]],list(truth))
        for i,off in truth.items():
            hit=seen[i]["event"]
            self.assertLess(abs(hit["offset"]-off),15)
            bars={s["peer"]//16 for s in hit["proof"]}
            self.assertGreaterEqual(len(bars),2)
            self.assertNotIn(i//16,bars)
        # No agreement when the secondary layer is displaced relative to the source.
        self.assertFalse(any(r["event"] for r in self.detect(raw,np.roll(self.data,91,axis=0))))
        self.assertTrue(all(r["event"] is None for r in self.blank))

    def test_noise_and_tails_without_attacks(self):
        t=np.arange(len(self.data))[:,None]
        for signal in (self.data, self.rng.normal(0,.025,self.data.shape),
                       np.tile(np.sin(t*1.77)*.045,(1,2))):
            self.assertFalse(any(r["event"] for r in self.detect(signal,signal)))
        noise=self.rng.normal(0,.05,(5400,2))*np.exp(-np.arange(5400)[:,None]/2800)
        for p in self.q[::16]:
            self.data[p-2700:p+2700]=noise
        result=self.detect(self.data,self.data)
        self.assertFalse(any(r["event"] for r in result[::16]))

    def test_one_other_bar_or_inconsistent_timings_are_insufficient(self):
        a=[dict(offset=n,peer=k,corr=.86) for n,k in [(35,3),(36,7),(37,11),(38,15)]]
        self.assertIsNone(_coherent(a,self.rate))
        b=[dict(offset=n,peer=k,corr=.86) for n,k in [(36,35),(350,51),(351,67)]]
        self.assertIsNone(_coherent(a+b,self.rate))

    def test_reject_invalid_source_and_preserve_already_detected_events(self):
        for r in self.blank:
            r.update(event=dict(method="previous",offset=-4),frame=r["guide"]-4)
        self.assertEqual(self.detect(self.data,self.data),self.blank)
        with self.assertRaises(ValueError):
            self.detect(self.data,self.data,1)
        with self.assertRaises(ValueError):
            self.detect(self.data[:,0], self.data)
