"""Interleaved low notes with opposing stereo directions."""
import numpy as np
import pytest

from superdj.pulse_overlap_bass import separate_bass


def duet(rate, seed, shift=0.):
    rng = np.random.default_rng(seed)
    t = round(.135*rate)
    f = t+round(rng.uniform(.010,.018)*rate)
    age = np.arange(round(.064*rate))/rate
    pitch = rng.uniform(86,166)
    x = rng.normal(0., .0006, (round(.31*rate), 2))
    y = rng.normal(0., .0006, x.shape)
    low = np.sin(2*np.pi*pitch*age+.07)*.18*np.exp(-age/.022)
    high = np.sin(2*np.pi*(135*age-480*age**2)+.55)*.17*np.exp(-age/.017)
    high *= np.clip((age+1/rate)/rng.uniform(.0003,.0018),0.,1.)
    for raw, delay in ((x, 0), (y, round(shift*rate))):
        raw[t:t+len(low)] += low[:,None]*[1., .95]
        raw[f+delay:f+delay+len(high)] += high[:,None]*[1., -.83]
    return x, y, t, f


@pytest.mark.parametrize("rate, seed", [(44100, 0), (48000, 1), (96000, 2)])
def test_later_bass_is_independent_of_previous_beat(rate, seed):
    x, y, first, second = duet(rate, seed)
    hit = separate_bass(x, y, first, rate)
    assert hit and abs(hit[0]-second) <= 1
    assert len(hit[1]) == 3 and abs(max(hit[1])-min(hit[1])) <= 2
    assert not separate_bass(x, np.zeros_like(y), first, rate)
    for lag in (-.00035,.00035,-.001,.001,-.017,.017):
        assert not separate_bass(x, duet(rate, seed, lag)[1], first, rate)


def test_lone_mono_decay_or_clipped_tail_cannot_create_second_hit():
    x,y,p,q = duet(48000, 1)
    mono = np.repeat(x[:, :1], 2, axis=1)
    assert separate_bass(mono, y, p, 48000) is None
    assert separate_bass(x[:q], y[:q], p, 48000) is None
