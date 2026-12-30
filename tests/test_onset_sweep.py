"""Blind timing and abstention controls for a decaying, moving carrier."""
import json

import numpy as np
import pytest

from superdj.onset_sweep_model import _innovation, _tone
from superdj.onset_spatial import spatial_sweep


def example(rate, offset=0, angle=.48, end=71, peak=158, speed=.067, ramp=.0012):
    rng = np.random.default_rng(108)
    guide = round(.14*rate)
    at = guide+offset
    time = (np.arange(round(.34*rate))-at)/rate
    bg = .089*np.sin(2*np.pi*87*time+.1)+.048*np.cos(2*np.pi*470*time)
    x = np.outer(bg, [.68, .68])+rng.normal(0, .0005, (len(time), 2))
    t = np.maximum(0., time)
    phase = 2*np.pi*(end*t+(peak-end)*(-np.expm1(-speed*1000*t))/(1000*speed))
    beat = .21*np.sin(phase+.49)*np.exp(-t/.017)*np.clip((time+1./rate)/ramp, 0, 1)
    x += np.outer(beat, [np.cos(angle), np.sin(angle)])
    return x.astype(np.float32), guide, at


@pytest.mark.parametrize("rate", [32000, 44100, 48000, 88200, 96000])
@pytest.mark.parametrize("angle", [-.60, .38])
def test_carrier_is_timed_from_samples_at_different_pans_and_rates(rate, angle):
    x, g, n = example(rate, round(rate*.01375), angle)
    v = spatial_sweep(x, g, round(rate*.128), g-round(.005*rate), rate)
    assert v["frame"] == n
    assert v["method"] == "spatial_sweep" and v["advisory_only"]
    assert len(v["trials"]) == 8
    assert max(abs(z-n) for z in v["trials"])*4000 <= rate
    assert {s["order"] for s in v["stereo"]} == {1, 2, 4}
    json.dumps(v, allow_nan=False)


def test_timing_is_stable_across_independent_sample_and_clock_shifts():
    rate = 48000
    for shift in (-816, -24, 0, 24, 816):
        x, g, n = example(rate, -1100+shift, -.38)
        k = spatial_sweep(x, g-24, 6080, g+400, rate)
        assert k and abs(k["frame"]-n) <= 1
        z = spatial_sweep(x[:, ::-1]*-.65, g+24, 6080, g+400, rate)
        assert z and abs(z["frame"]-n) <= 1


def test_tone_derivatives_cover_both_quadratures_and_rise():
    t = np.linspace(-4.312, 22.094, 706)
    p = np.array([-.57, .41, .47, .39, .037, .065, -.142, 1.174])
    analytic = _tone(t, p, True)
    for k, step in enumerate(np.eye(len(p))*1.e-6):
        est = (_tone(t, p+step)-_tone(t, p-step))*5.e5
        np.testing.assert_allclose(analytic[:, k], est, atol=1.e-7, rtol=2.e-6)


def test_predictor_learns_strictly_from_the_left_flank():
    rng = np.random.default_rng(7)
    a = rng.normal(0, .1, size=(1000, 2))
    b = a.copy()
    b[604:] = rng.normal(0, 5., size=b[604:].shape)
    x, weights = _innovation(a, 600, 4)
    y, weights2 = _innovation(b, 600, 4)
    np.testing.assert_array_equal(weights, weights2)
    np.testing.assert_array_equal(x[:600], y[:600])
    assert np.mean(y[600:]**2) > 500*np.mean(x[600:]**2)
    assert np.isfinite(_innovation(np.zeros_like(a), 600, 4)[1]).all()


def test_nearby_protected_or_missing_centre_is_not_a_license_to_move():
    x, g, n = example(48000, 725)
    for prior in (n, n+130, None, g+3100):
        assert spatial_sweep(x, g, 6200, prior, 48000) is None
    for start in (1000, len(x)-1000):
        assert spatial_sweep(x, start, 6200, start, 48000) is None
    assert spatial_sweep(x, g, 6200, g, 16000) is None
    assert spatial_sweep(x[:, 0], g, 6200, g, 48000) is None
    x[n, 0] = np.nan
    assert spatial_sweep(x, g, 6200, g, 48000) is None


def test_steady_note_silence_rising_pitch_and_a_rival_attack_do_not_qualify():
    x, g, n = example(48000, -700)
    y, _, _ = example(48000, 790)
    # Both starts are credible. Neither may suppress the other.
    rising, _, _ = example(48000, 510, peak=68., end=155.)
    note = np.sin(np.arange(len(x))*.011)
    prior = g-242
    for wave in (np.zeros_like(x), np.column_stack((note, note)), rising, x+y):
        assert spatial_sweep(wave, g, 6200, prior, 48000) is None
