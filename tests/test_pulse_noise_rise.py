import numpy as np
import pytest

from superdj import pulse_noise_rise
from superdj.pulse_reconcile import merge_observations


def _scene(rate):
    p = round(rate*.14)
    rng = np.random.default_rng(2831)
    t = np.arange(round(.3*rate))/rate
    x = .013*np.sin(290*2*np.pi*t[:, None]+[.1, .2])
    x += rng.normal(0, .0003, x.shape)
    y = .2*x + rng.normal(0, .0001, x.shape)
    s = np.arange(round(.055*rate))/rate
    burst = np.minimum((s+1/rate)/.0019, 1.)*np.exp(-s/.018)
    hit = (burst*rng.normal(0,.14,len(s)))[:,None]*[.9, -.42]
    x[p:p+len(s)] += hit
    y[p:p+len(s)] += hit*[.93,.89]
    return p, x, y


@pytest.mark.parametrize("rate", [44100, 48000, 96000])
def test_broadband_at_two_scales_and_shifted_layer(rate):
    p, x, y = _scene(rate)
    t = p+round(.00042*rate)
    hit = pulse_noise_rise._locate(x, y, t, rate)
    assert hit and abs(hit[0]-p)*1.e6 <= 250*rate
    for shift in (-.017, -.001, -.00035, .00035, .001, .017):
        assert not pulse_noise_rise._locate(x, np.roll(y, round(rate*shift), axis=0), t, rate)
    assert not pulse_noise_rise._locate(x, np.zeros_like(y), t, rate)
    assert not pulse_noise_rise._locate(x, y, 0, rate)


def test_change_preserves_earlier_evidence_and_respects_locks():
    rate = 48000
    p, x, y = _scene(rate)
    offset = 2036
    row = dict(slot=0, frame=p+offset+21, guide=p+offset, reason="causal_edge",
               event=dict(prior_frame=p+offset-12, offset=21, prior={"raw_agreement": False}))
    def propose(r):
        return pulse_noise_rise.refine(x, y, [p], rate, offset, [r], [dict(reason="noise")], [])
    proof = propose(row)
    assert len(proof) == 1
    updated = merge_observations([row], proof, rate)[0]
    assert abs(updated["frame"]-p-offset) <= 12
    assert updated["event"]["prior"] == row["event"]
    for field in ("manual", "locked", "clipped", "close_pair", "chirp_fit"):
        for protected in (dict(row, **{field:True}), dict(row, event=dict(row["event"], **{field:True}))):
            assert not propose(protected)
            assert merge_observations([protected], proof, rate)[0] == protected
    assert not propose(dict(row, event=dict(row["event"], prior_frame=row["frame"]-3)))
    assert not propose(dict(row, event=dict(row["event"], prior={"raw_agreement": True})))
