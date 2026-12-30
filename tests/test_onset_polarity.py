"""Directional attacks, not falling corners of a sustained carrier."""
import numpy as np
import pytest

from superdj.onset_polarity import _polarity, predicted_corner


@pytest.mark.parametrize("rate", [32000, 44100, 48000, 96000])
def test_linear_forecast_uses_only_the_past_and_requires_a_new_attack(rate):
    rng = np.random.default_rng(42)
    at = round(.084*rate)
    t = np.arange(round(.16*rate))-at
    x = rng.normal(0, .00007, (len(t), 2))
    axis = np.array([.8, .6])
    rise = np.sin(2*np.pi*111*t/rate+.29)*np.clip((t+1)/round(.0003*rate), 0, 1)
    x += .25*np.outer(rise, axis)
    proof = predicted_corner(x, at, at+round(.003*rate), axis, 110, rate)
    assert proof["predictions"][0]["impulse"] > 3
    assert len(proof["predictions"]) == 3
    assert predicted_corner(x, at, None, -axis, 110, rate) is None
    assert predicted_corner(x, at, at-round(.014*rate), axis, 110, rate) is None
    assert predicted_corner(x, rate//100, None, axis, 110, rate) is None
    assert predicted_corner(x, len(x)-5, None, axis, 110, rate) is None


def test_reject_ending_corner_falling_slope_or_unrelated_high_tone():
    before, after = np.linspace(.10, .20, 200), np.linspace(.21, .22, 100)
    assert _polarity(before, after, 48000, 160)
    assert _polarity(-before, -after, 48000, 160) is None
    assert _polarity(before, np.linspace(.21, .1, 100), 48000, 160) is None
    assert _polarity(before, after, 48000, 4100) is None
