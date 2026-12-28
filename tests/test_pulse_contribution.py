"""Known shifts and nulls for the diagnostic two-source readback."""
import json

import numpy as np
import pytest
from scipy.signal import butter, sosfilt

from superdj.pulse_contribution import challenge_position, conditional_position


def pair(rate):
    rng = np.random.default_rng(rate+5267)
    a, b = rng.normal(0., .1, (2, rate//2, 2))
    cut = butter(2, 3900, fs=rate, output="sos")
    return [sosfilt(cut, t, axis=0) for t in (a, b)]


@pytest.mark.parametrize("rate", [16000, 44100, 48000, 96000])
@pytest.mark.parametrize("offsets", [(0, 0), (1.75, -2.25), (-4., 7.)])
def test_unrelated_tracks_prove_two_independent_lags(rate, offsets):
    x, y = pair(rate)
    d, e = [round(rate*ms*.001) for ms in offsets]
    summed = .64*np.roll(x, d, axis=0)+.52*np.roll(y, e, axis=0)
    before = [t.copy() for t in (summed, x, y)]
    test = challenge_position(summed, [x, y], rate//4, rate)
    assert test["supported"] == ["tail", "head"]
    assert len(test["trials"]) == 17 and test["advisory_only"]
    assert test["tail"]["observations"] == [d]*4
    assert test["head"]["observations"] == [e]*4
    assert json.loads(json.dumps(test, allow_nan=False)) == test
    for new, old in zip((summed, x, y), before):
        np.testing.assert_array_equal(new, old)


def test_tones_absent_copies_and_lone_decks_cannot_supply_a_pair():
    r = 48000
    x, y = pair(r)
    tone = np.tile(np.sin(np.arange(len(x))[:, None]*2*np.pi/80), (1, 2))
    for summed, sources in [(x, [x, y]), (y, [x, y]), (x*0., [x, y]),
                            (x+y, [x, x]), (x+y, [y, y]), (x+y, [x, -x]),
                            (x+tone, [x, tone]), (x+y, [x, x*0.])]:
        z = challenge_position(summed, sources, r//4, r)
        assert not z["supported"]
        assert z["status"] == "unresolved"


def test_repeated_alternatives_and_slowly_varying_levels():
    rate = 48000
    x, y = pair(rate)
    loop = np.tile(x[:1200], (20, 1))
    z = conditional_position(loop+y, [loop, y], 12000, rate)
    assert z["tail"] is None
    gain = np.linspace(.35, .65, len(x))[:, None]
    z = challenge_position(gain*x+(1-gain)*y, (x, y), 12000, rate)
    assert z["supported"] == ["tail", "head"]


def test_incomplete_and_invalid_contexts():
    rate = 48000
    x, y = pair(rate)
    summed = .5*(x+y)
    check = lambda a, b: challenge_position(summed, a, b, rate)
    for i in [0, len(x)-1]:
        assert check([x,y], i)["status"] == "incomplete_context"
    assert check([x,y], 5000)["status"] == "incomplete_challenge"
    for src, i in [([x, y], -1), ([x, y], True), ([x, y], len(x)), ([x], 12000),
                   ([x, y[:-1]], 12000), ([x, y[:,0]], 12000), ([x.astype(int), y], 12000)]:
        with pytest.raises(ValueError):
            check(src, i)
    x[12000] = np.nan
    with pytest.raises(ValueError):
        check([x, y], 12000)
