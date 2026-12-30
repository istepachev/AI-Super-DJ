"""An audible pitch alone cannot move a timestamp."""
from copy import deepcopy

import numpy as np
import pytest

from superdj.attack_curvature import pitched_corner
from superdj.attack_review import _counts


def make_note(rate=48000, f=820., length=.00055, phase=.64, sign=-1.):
    at = round(.18*rate)
    centre = at-round(.014*rate)
    x = np.random.default_rng(8149).normal(0., .000025, (2*at, 2))
    t = np.arange(at)/rate
    tap = .18*np.sin(2*np.pi*f*t+phase)*np.exp(-45*t)
    tap *= np.minimum(1., t/length)
    x[at:] += tap[:, None]*[1., sign*.65]
    return x.astype("float32"), centre, at, at+round(.002*rate)


@pytest.mark.parametrize("rate", [22050, 32000, 44100, 48000, 96000])
@pytest.mark.parametrize("frequency", [492., 820.])
def test_ramp_and_independent_curvature_are_measured_together(rate, frequency):
    x, centre, at, prior = make_note(rate=rate, f=frequency, length=.00065)
    original = x.copy()
    p = pitched_corner(x, centre, round(.06*rate), rate, prior)
    assert p is not None
    assert np.array_equal(x, original)
    assert p["method"] == "curvature"
    assert p["frame"] == p["trials"][0] and len(p["trials"]) == 7
    assert all(abs(n-at)*4000 <= rate for n in p["trials"])
    assert {v["order"] for v in p["corners"]} == {3, 4, 5}
    assert max(p["trials"])-min(p["trials"]) <= rate/8000


def test_withheld_markers_stay_unset_and_existing_precise_markers_survive():
    x, c, at, prior = make_note(length=.00065)
    assert pitched_corner(x, c, 2800, 48000, None) is None
    assert pitched_corner(x, c, 2800, 48000, at) is None
    assert pitched_corner(x, c, 10, 48000, prior) is None
    assert pitched_corner(np.zeros_like(x), c, 2800, 48000, prior) is None
    assert pitched_corner(x, 10, 2800, 48000, prior) is None


@pytest.mark.parametrize("phase", [.15, .55, 1.1])
def test_slow_rise_does_not_jump_to_a_sharper_corner(phase):
    x, c, _, prior = make_note(phase=phase, length=.0026)
    assert pitched_corner(x, c, 2880, 48000, prior) is None


def test_review_does_not_count_missing_views_as_measurements():
    x, c, _, prior = make_note(length=.00065)
    p = pitched_corner(x, c, 2880, 48000, prior)
    probes = [pitched_corner(x, c+n, 2880, 48000, prior) for n in (-24, 24)]
    row = dict(proposal=p, tone_rechecks=probes,
               source_rechecks=[n for r in probes for n in r["trials"]])
    assert _counts(row) == [7, 7, 7]
    for key in ("corners", "views", "trials"):
        bad = deepcopy(row)
        bad["tone_rechecks"][0][key].pop()
        with pytest.raises(ValueError):
            _counts(bad)
    row["proposal"]["corners"][2]["order"] = 3
    with pytest.raises(ValueError):
        _counts(row)
