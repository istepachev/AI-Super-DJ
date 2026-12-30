"""Cross-check low-band slope recovery, drift and unsuitable witnesses."""
import pytest
import numpy as np
from superdj.attack_bass import bass_slope

def drop(rate, seed, shift=0.):
    rng = np.random.default_rng(seed)
    n = rate//2
    x = rng.normal(0., .00065, (n, 2))
    t = n//2 + round(rate*shift)
    u = np.arange(round(rate*.05))/rate
    phase = 2*np.pi*(56*u+102*(1.-np.exp(-78*u))/78)
    gate = np.minimum(1., (np.arange(len(u))+1)/max(1, round(.00073*rate)))
    y = .2*gate*np.sin(phase+.38)*np.exp(-41*u)
    x[t:t+len(y)] += np.outer(y, [.95, -.49])
    return x.astype('float32'), t


@pytest.mark.parametrize("rate", [32000, 44100, 48000, 88200, 96000])
@pytest.mark.parametrize("us", [-1000, -500, 0, 500, 1000])
def test_sweep_first_sample_not_the_grid_or_the_peak(rate, us):
    x, t = drop(rate, rate, -.017)
    before = x.copy()
    at = t+round(rate*us/1_000_000)
    observation = bass_slope(x, at, rate, at if us else None)
    assert observation and observation["method"] == "bass_slope"
    assert len(observation["trials"]) == 7
    assert {q["shift"] for q in observation["views"]} == {
        -2*round(rate*.000375), -round(rate*.000375), 0}
    assert max(abs(p-t) for p in observation["trials"]) <= 2
    assert observation["frame"] in observation["trials"]
    assert np.array_equal(before, x)


def test_lone_spike_constant_carrier_silence_reversed_and_truncated():
    rate = 48000
    x, t = drop(rate, 4)
    constant = np.repeat(np.sin(2*np.pi*122*np.arange(len(x))/rate)[:, None], 2, axis=1)
    spike = np.zeros_like(x)
    spike[t] = [.9, -.6]
    for v in x[::-1], spike, constant, np.zeros_like(x), x[:t+8]:
        assert bass_slope(v, t, rate, None) is None
    assert bass_slope(x, t, rate, t) is None
    assert bass_slope(x, 0, rate, t) is None


def test_competing_fits_block_new_marker_even_with_a_majority(monkeypatch):
    x, t = drop(48000, 4)
    def remap(source, anchor, rate, *, floor_ratio):
        return dict(frame=t+(7 if anchor < t else 0), sensitivity_us=1., residual=.01)
    monkeypatch.setattr("superdj.attack_bass.stereo_fit", remap)
    assert bass_slope(x, t, 48000, None) is None
