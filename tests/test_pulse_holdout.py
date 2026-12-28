"""The measured bar must have no influence on the reference profile."""
import numpy as np
import pytest

from superdj import review_percussion as rp


@pytest.mark.parametrize("meter", [3, 4])
@pytest.mark.parametrize("count", [13, 17, 23, 24, 25, 26, 32, 49, 65, 128])
def test_medians_exclude_entire_bar_exactly(monkeypatch, meter, count):
    seed = 10413+count+meter
    rng = np.random.default_rng(seed)
    rate = 16000
    bars = np.delete(np.arange(count+3), [0, 7, count-2])//meter
    x = rng.normal(size=(count, 720, 3))
    x[:, :, 1] = np.rint(x[:, :, 1])
    x[1::5, :, 2] = 0.
    x[3] = x[2]
    original = x.copy()
    monkeypatch.setattr(rp, "_transient", lambda value, sample_rate: value)
    entries = list(rp._held_out_profiles(x, bars, rate))
    valid = [bar for bar in np.unique(bars) if np.sum(bars != bar) >= 12]
    assert len(entries) == len(valid)
    for bar, (keep, profile) in zip(valid, entries):
        assert np.array_equal(keep, bars != bar)
        independent = rp._normalised_bars(x[keep], rate)
        expected = np.median(independent, axis=0)
        assert np.array_equal(profile, expected)
    assert np.array_equal(x, original)


def test_bar_is_excluded_even_after_clipping(monkeypatch):
    rate = 44100
    bars = (1+np.arange(38))//4
    data = np.random.default_rng(11).normal(0., .015, (38, 2048, 3))
    monkeypatch.setattr(rp, "_transient", lambda value, sample_rate: value)
    expected = list(rp._held_out_profiles(data, bars, rate))[3][1]
    data[bars == 3] = np.sign(data[bars == 3])*100
    found = list(rp._held_out_profiles(data, bars, rate))[3][1]
    assert np.array_equal(found, expected)
