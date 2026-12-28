"""An aligned recording can contain a delayed or missing instrument."""
import numpy as np
import pytest

from superdj.pulse_delay import aligned
from superdj.pulse_tonal_edge import carrier_onset, _clock


def signals(rate, freq=3350., rise=.00065):
    rng = np.random.default_rng(7633)
    t = round(.14*rate)
    background = rng.normal(0., .00075, (2*t, 2))
    clock = .065*background + rng.normal(0., .000015, background.shape)
    time = np.arange(round(.06*rate))/rate
    partial = np.sin(2*np.pi*freq*time+.4)
    partial *= np.minimum(1., (time+1./rate)/rise)*.21*np.exp(-time/.016)
    y = np.zeros_like(background)
    y[t:t+len(time)] = partial[:, None]*[.68, -.94]
    return background, clock, y, t


@pytest.mark.parametrize("rate", [44100, 48000, 96000])
def test_carrier_requires_growth_and_an_unshifted_rise(rate):
    x, bed, h, t = signals(rate)
    now = x+h
    assert not carrier_onset(now, bed, t, rate)
    assert not carrier_onset(x, bed+.05*h, t, rate)
    assert not carrier_onset(now, np.zeros_like(now), t, rate)
    assert not carrier_onset(now, bed+.05*h, 0, rate)
    for polarity in (1, -1):
        layer = bed+polarity*.05*h
        z = carrier_onset(now, layer, t, rate)
        assert z and z["scene_delay"]["lag"]==0 and z["ramp"]["lag"]==0
        assert all(m["correlation"]*polarity>.9 for m in z["matches"])
        for shift in (-.017,-.005,-.001,-1/3350.,1/3350.,.0005,.001,.005,.017):
            samples = round(shift*rate)
            # Shift only the percussive component, leaving an exact time
            # reference at zero. Try moving the entire stem as a control.
            delayed = bed+polarity*.05*np.roll(h, samples, axis=0)
            for other in (delayed, np.roll(layer, samples, axis=0)):
                assert not carrier_onset(now, other, t, rate)
                assert not aligned(now, other, t, rate, {}, require=True)


def test_stationary_tone_does_not_acquire_an_onset():
    rate = 48000
    t = 6000
    x = np.sin(np.arange(2*t)*2*np.pi*3450/rate)[:, None]*np.array([[.4,.7]])
    assert not carrier_onset(x, x, t, rate)


def test_resolve_frequency_votes_before_examining_proximity_to_zero(monkeypatch):
    from superdj import pulse_tonal_edge as m
    monkeypatch.setattr(m, 'local_delay', lambda *args: None)
    def clock(votes):
        def as_views(*args):
            return {n:dict(lag=lag) for n,lag in enumerate(votes)}
        monkeypatch.setattr(m,'_band_clock',as_views)
        return _clock(None,None,0,48000,3300.)
    assert clock([0,0])["lag"] == 0.
    assert clock([0,1,39])["lag"] == .5
    assert not clock([0,37,39])
    assert not clock([0,37])
    assert not clock([0,4,8])
    assert not clock([0])
