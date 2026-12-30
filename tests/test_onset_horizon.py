"""An aperture limitation is different from weak or conflicting observations."""
from copy import deepcopy

import numpy as np
import pytest

from superdj import onset_horizon as checks


def _case(rate, seconds):
    radius = rate//4
    samples = np.random.default_rng(952).normal(0, .04, (2*radius, 2)).astype(np.float32)
    offset = round(rate*seconds)
    return samples, np.roll(samples, offset, axis=0), radius, offset


@pytest.mark.parametrize("rate", [32000, 44100, 48000, 96000])
@pytest.mark.parametrize("seconds", [-.0076, .0076])
def test_one_missing_probe_moves_with_the_audio(rate, seconds):
    source, deck, n, lag = _case(rate, seconds)
    signal = deck.copy()
    report = checks.standalone(source, deck, n, n, rate)
    assert np.array_equal(signal, deck)
    assert report["advisory_only"] and report["span"] == [lag, lag]
    old = report["regular"]
    assert sum(v[1] == "insufficient" for v in old[0]) == 1
    for d, (values, _) in report["expanded"]["records"]:
        assert all(w[2] == [lag+d, lag+d] for w in values)
    bad = deepcopy(report["expanded"])
    bad["records"][1][1][0][0][2] = [lag, lag]
    assert checks.conclude("isolated", old, bad, rate) is None
    bad["records"].pop()
    with pytest.raises(ValueError):
        checks.conclude("isolated", old, bad, rate)


def test_refuse_vetoes_and_no_aperture_problem():
    source, deck, n, lag = _case(48000, .008)
    report = checks.standalone(source, deck, n, n, 48000)
    old = report["regular"]
    bad = deepcopy(old)
    missed = next(v for v in bad[0] if v[2] is None)
    missed[1] = "conflict"
    assert checks.boundary("isolated", bad, 48000) is None
    bad = deepcopy(old)
    for v in bad[0]:
        if v[2] is not None:
            v[2] = [0, 0]
    assert checks.boundary("isolated", bad, 48000) is None
    bad = deepcopy(old)
    bad[0][-1] = [24, "insufficient", None]
    assert checks.boundary("isolated", bad, 48000) is None
    with pytest.raises(ValueError):
        checks.boundary("transfer", old, 48000)
    for offset in (0, .0005, .001, -.003, -.011):
        y = np.roll(source, round(offset*48000), axis=0)
        assert checks.standalone(source, y, n, n, 48000) is None
    assert checks.standalone(source, deck*0, n, n, 48000) is None
    assert checks.standalone(source, deck, 2, 2, 48000) is None


def test_sum_requires_both_sets_of_four_real_absence_trials():
    source, deck, n, lag = _case(44100, -.008)
    other = np.random.default_rng(27).normal(0, .004, source.shape).astype("f4")
    result = checks.master(source, deck+other, other, n, n, 44100)
    assert result["span"] == [lag, lag]
    old = result["regular"]
    extra = result["expanded"]
    assert len(old[1]) == len(extra["records"][0][1][1]) == 4
    extra["records"][0][1][1][0] = ["direct", [lag, lag]]
    assert checks.conclude("master", old, extra, 44100) is None
    old[1][2] = ["masked", [lag, lag]]
    assert checks.boundary("master", old, 44100) is None
    assert checks.master(source, deck.copy(), deck.copy(), n, n, 44100) is None
