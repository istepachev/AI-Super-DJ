"""Independent drum probes with a stable or deliberately unstable stereo image."""
from copy import deepcopy
import json

import numpy as np
import pytest

from superdj.attack_glide import glide, valid_glide


def rising_bass(rate=48000, pitch=92., slope=1450., same=False, snr=.0004):
    rng = np.random.default_rng(rate)
    at = round(.135*rate)
    t = np.arange(-at, at)/rate
    base = .026*np.cos(2*np.pi*166*t)+.014*np.cos(2*np.pi*615*t+.28)
    x = base[:, None]*[1., .77] + rng.normal(0., snr, (2*at, 2))
    age = t[at:]
    tap = .16*np.cos(2*np.pi*(pitch*age+slope*age**2/2)+.32)
    tap *= np.exp(-49*age)*np.minimum(1., (age+1/rate)/.00186)
    x[at:] += tap[:, None]*[1., .77 if same else -.86]
    return x.astype("float32"), at, at-round(rate*.0009)


@pytest.mark.parametrize("rate", [22050, 32000, 44100, 48000, 96000, 192000])
@pytest.mark.parametrize(("pitch", "slope"), [(92., 1450.), (123., -1720.)])
def test_both_rising_and_falling_glides_have_a_measured_start(rate, pitch, slope):
    x, t, p = rising_bass(rate, pitch, slope)
    saved = x.copy()
    for trial in (x, x[:, ::-1]):
        h = glide(trial, p, rate, p)
        assert h and valid_glide(h)
        assert h["frame"] == t and all(q == t for q in h["trials"])
        assert json.loads(json.dumps(h, allow_nan=False)) == h
    assert np.array_equal(x, saved)


def test_coherent_prior_and_new_moving_body_are_both_required():
    for params in ({"same": True}, {"slope": 0.}, {"snr": .015}):
        x, t, p = rising_bass(**params)
        assert glide(x, p, 48000, p) is None
    x, t, p = rising_bass()
    for k in (t, t-12, t+12, None):
        assert glide(x, p, 48000, k) is None
    assert glide(x, 100, 48000, p) is None
    assert glide(x, len(x)-100, 48000, p) is None
    assert glide(np.zeros_like(x), p, 48000, p) is None
    x[:p-900] = x[:p-900, ::-1]
    assert glide(x, p, 48000, p) is None


def test_glide_receipts_include_sound_and_every_independent_span():
    x, t, p = rising_bass()
    proof = glide(x, p, 48000, p)
    assert valid_glide(proof)
    for k, v in (("pre", 1), ("post", 2), ("noise", .5), ("length", 0.),
                 ("jitter", .12), ("frame", t-14)):
        bad = deepcopy(proof)
        bad["views"][1][k] = v
        assert not valid_glide(bad)
