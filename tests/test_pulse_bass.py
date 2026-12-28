import numpy as np
import pytest

from superdj.pulse_bass import _repeated, _similar_beds, verify_bass


def music(rate):
    # Repeating bass, with a different measured hit over just one occurrence.
    n = rate*3
    rng = np.random.default_rng(2013)
    x = rng.normal(0., .0007, (n, 2))
    y = rng.normal(0., .0005, (n, 2))
    tick = round(rate*1.5)
    beat = round(rate*.49)
    frames = [tick-beat, tick, tick+beat]
    h = round(.068*rate)
    t = np.arange(round(.060*rate))/rate
    bass = np.sin(2*np.pi*(210*t-690*t*t)+.3)*.13*np.exp(-t/.014)
    bass += .023*np.exp(-t/.011)*np.cos(2*np.pi*450*t)
    for pt in frames:
        start = pt-round(.012*rate)
        x[start:start+len(t)] += bass[:, None]*[1., .91]
    carrier = np.sin(2*np.pi*(115*t-320*t*t)+.1)*.10*np.exp(-t/.019)
    hit = (carrier*np.minimum(1., (t+1/rate)/.0015))[:, None]*[1., .83]
    x[tick:tick+len(t)] += hit
    y[tick:tick+len(t)] += hit
    return x.astype('float32'), y.astype('float32'), frames, h


def repeats(x, y, f, h, r):
    power = np.mean(y[f:f+round(.015*r)].astype(float)**2)
    return _repeated(x, y, f, h, r, power)


@pytest.mark.parametrize("rate", [16000, 44100, 48000, 96000])
def test_two_references_chosen_before_attack(rate):
    x, y, (left, centre, right), h = music(rate)
    original = x.copy()
    estimates = list(_similar_beds(x, centre, rate))
    assert len(estimates) == 2
    assert {pt for _,pt in estimates} == {left, right}
    refs = repeats(x, y, centre, h, rate)
    assert len(refs) == 2
    assert all(len(obs["matches"]) == 2 for obs in refs)
    assert len(verify_bass(x, y, centre, rate)) == 2
    assert np.array_equal(original, x)
    # Selection may not rely on the new sound or the end of the attack.
    x[centre:centre+h] *= -.1
    assert list(_similar_beds(x, centre, rate)) == estimates
    assert not repeats(x, y, centre, h, rate)


def test_ambiguous_overlap_holdout_and_unrelated_estimate():
    r = 48000
    x, y, (left, centre, right), h = music(r)
    for shift in (48, -144, 816):
        z = np.roll(y, shift, axis=0)
        assert not repeats(x, z, centre, h, r)
        assert not verify_bass(x, z, centre, r)
    # A competing hit is not a clean reference. One clean instance cannot vote twice.
    z = y.copy()
    z[left:left+h] = y[centre:centre+h]
    assert not repeats(x, z, centre, h, r)
    x[right-135:right-20] *= -1
    assert not repeats(x, y, centre, h, r)


def test_no_stroke_from_silence_or_flat_bass():
    x, y, (_, tick, _), h = music(48000)
    flat = np.full_like(x, .05)
    assert not verify_bass(x, flat, tick, 48000)
    assert not verify_bass(flat, y, tick, 48000)
    assert not verify_bass(x, y, h-1, 48000)
    assert not verify_bass(x, y, len(x)-h+1, 48000)
