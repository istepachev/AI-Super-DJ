"""A pitched attack can have a louder second corner. Keep its onset."""
from copy import deepcopy
import json

import numpy as np
import pytest

from superdj.attack_ramp import slope_pair
from superdj.attack_review import _counts



def sound(rate=48000, freq=122., sign=-1., length=.00085, strength=.19, noise=.000002):
    start = int(.1*rate)
    data = np.random.default_rng(81459).normal(0., noise, (start*2, 2))
    t = np.arange(start)/rate
    envelope = np.minimum(1., (np.arange(start)+1)/max(1, round(length*rate)))
    wave = strength*envelope*np.exp(-56*t)*np.sin(2*np.pi*t*freq+.85)
    data[start:] += wave[:, None]*[1., sign*.79]
    return data.astype("float32"), start, start-round(.0017*rate)

@pytest.mark.parametrize("rate", [22050, 32000, 44100, 48000, 88200, 96000, 192000])
@pytest.mark.parametrize(("f", "duration", "sign"), [(77., .00124, 1.),
                                                      (330., .00085, -1.),
                                                      (575., .00053, -1.)])
def test_separated_corners_are_measured_on_both_channels(rate, f, duration, sign):
    raw, at, old = sound(rate, f, sign, duration)
    shadow = raw.copy()
    for shift in (-round(.0005*rate), 0, round(.0005*rate)):
        item = slope_pair(raw, old+shift, rate, old)
        assert item is not None
        assert item["frame"] == at and item["trials"] == [at]*3
        assert item["end"] == at+round(duration*rate)
        assert all(v["end"] == item["end"] for v in item["views"])
        assert all(v["axis"][0]*v["axis"][1]*sign > 0 for v in item["views"])
        assert json.loads(json.dumps(item, allow_nan=False)) == item
    assert np.array_equal(raw, shadow)


@pytest.mark.parametrize("defect", ["silence", "dc", "clip", "click", "fading", "steady",
                                    "rising_noise", "doubled", "isolated_corner", "reversed"])
def test_a_second_impulse_without_a_coherent_new_body_does_not_count(defect):
    rate = 48000
    raw, t, p = sound(rate)
    x = np.zeros_like(raw)
    if defect == "dc":
        x[t:] = np.minimum(1., (np.arange(t)+1)/73.)[:, None]
    elif defect == "clip":
        x = raw.clip(-.016, .016)
    elif defect == "click":
        x[t:t+32] = 1.
    elif defect == "fading":
        x = raw.copy()
        x[:t] = .45
    elif defect == "steady":
        x[:, :] = .12*np.sin(2*np.pi*122*np.arange(2*t)/rate)[:, None]
    elif defect == "rising_noise":
        x[t:] = np.random.default_rng(16).normal(0., .18, (t, 2))
    elif defect == "doubled":
        x = raw + np.roll(raw, 108, axis=0)
    elif defect == "isolated_corner":
        x, _, _ = sound(rate, length=.00001)
    elif defect == "reversed":
        x = raw[::-1]
    assert slope_pair(x, p, rate, p) is None


def test_measured_prior_and_background_are_mandatory():
    x, t, p = sound()
    for loc, prior in ((p, None), (p, t), (p, t+12), (p, t-12), (1, p), (t, t+440)):
        assert slope_pair(x, loc, 48000, prior) is None


def test_a_saved_measurement_does_not_count_a_missing_or_repeated_filter():
    x, t, p = sound()
    runs = [slope_pair(x, k, 48000, p) for k in (p, t-24, t+24)]
    cell = dict(proposal=runs[0], slope_rechecks=runs[1:],
                source_rechecks=[n for run in runs[1:] for n in run["trials"]])
    assert _counts(cell) == [3, 3, 3]
    for key, value in (("order", 34), ("end", t-4), ("gain", 1.)):
        bad = deepcopy(cell)
        bad["slope_rechecks"][0]["views"][0][key] = value
        with pytest.raises(ValueError):
            _counts(bad)
    cell["proposal"]["views"][2]["body"]["share"] = 0.
    with pytest.raises(ValueError):
        _counts(cell)
