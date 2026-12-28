"""Sound-backed controls for curvature correspondence on a mixed timeline."""
import json

import numpy as np
import pytest

from superdj.pulse_curvature import curvature_position, multiscale_position


def decks(rate):
    rng = np.random.default_rng(rate+91)
    a, b = rng.normal(0., .04, (2, rate//2, 2))
    t = np.arange(len(a)) / rate
    # A louder common pitched note must not mask the unrelated stereo detail.
    pitch = .4*np.sin(t[:, None]*2*np.pi*90)
    return [a+pitch, b+pitch]


@pytest.mark.parametrize("rate", [16000, 44100, 48000, 96000, 192000])
@pytest.mark.parametrize("times", [(.0, .0), (-.0032, .0005), (.007, -.006)])
def test_two_actual_delays_with_silence_and_offset_controls(rate, times):
    a, b = decks(rate)
    d, e = [round(rate*s) for s in times]
    m = .7*np.roll(a, d, axis=0)+.7*np.roll(b, e, axis=0)
    saved = [t.copy() for t in (a, b, m)]
    obs = curvature_position(m, (a, b), rate//4, rate)
    assert obs["supported"] == ["tail", "head"] and obs["advisory_only"]
    assert json.loads(json.dumps(obs, allow_nan=False)) == obs
    for role, lag in zip(obs["supported"], [d, e]):
        data = obs[role]
        assert len(data["observations"]) >= 4
        assert set(data["observations"]) == {lag}
        assert len(data["trials"]) == 12
        for label, delays in data["trials"].items():
            if label.startswith("sum_"):
                assert set(delays) == {lag+int(label[4:])}
            elif label.startswith("deck_"):
                assert set(delays) == {lag-int(label[5:])}
            else:
                assert not delays
    for p, q in zip(saved, (a, b, m)):
        np.testing.assert_array_equal(p, q)


def test_one_missing_contribution_identical_decks_and_local_dropout():
    rate = 48000
    t = rate//4
    a, b = decks(rate)
    assert curvature_position(a, (a, b), t, rate)["supported"] == ["tail"]
    assert curvature_position(b, (a, b), t, rate)["supported"] == ["head"]
    muted = a+b
    muted[t-140:t+140] = 0.
    for m, z in [(a, (a, a)), (a, (a, -a)), (muted, (a, b)), (0*a, (a, b))]:
        assert not curvature_position(m, z, t, rate)["supported"]
    unrelated = np.roll(b, rate//8, axis=0)
    assert not curvature_position(unrelated, (a, b), t, rate)["supported"]


def test_repeated_tone_and_ambiguous_peak_cannot_locate_a_position():
    rate = 48000
    a, b = decks(rate)
    tone = np.tile(np.sin(np.arange(len(a))[:, None]*2*np.pi/80), (1, 2))
    for x in [tone, np.tile(a[:1200], (20, 1))]:
        assert not curvature_position(x, (x, b), rate//4, rate)["supported"]


def test_bad_clocks_shapes_and_nonfinite_views():
    rate = 48000
    x, y = decks(rate)
    assert curvature_position(x, (x, y), 500, rate)["status"] == "incomplete_context"
    for m, decks_, at, sr in [(x, (x, y), -1, rate), (x, (x, y), 12000, 1000),
                              (x, (x,), 12000, rate), (x, (x, y[:-1]), 12000, rate),
                              (x[:, 1], (x, y), 12000, rate), (x, (x, y), True, rate)]:
        with pytest.raises(ValueError):
            curvature_position(m, decks_, at, sr)
    y[12000] = np.inf
    with pytest.raises(ValueError):
        curvature_position(x, (x, y), 12000, rate)


@pytest.mark.parametrize("rate", [16000, 44100, 48000, 96000])
def test_repeated_peak_fallback_requires_three_scales_and_correct_translation(rate):
    x, y = decks(rate)
    t = rate//4
    lag = round(.001*rate)
    m = np.roll(x, lag, axis=0)+.1*y
    z = multiscale_position(m, (x, y), t, rate)
    assert z["supported"] == ["tail"]
    assert z["tail"]["orders"] == [1, 2, 3]
    assert len(z["tail"]["scales"]) == 6
    assert {p["lag"] for p in z["tail"]["scales"]} == {lag}
    assert z["advisory_only"] and not z["head"]
    assert json.loads(json.dumps(z, allow_nan=False)) == z
    assert not multiscale_position(m, (x, x), t, rate)["supported"]
    assert multiscale_position(m, (x, y), 5, rate)["status"] == "incomplete_context"


def test_competing_bands_and_a_local_gap_are_not_confirmed():
    rate = 48000
    t = rate//4
    x, y = decks(rate)
    rng = np.random.default_rng(328)
    low = np.repeat(rng.normal(size=(len(x)//12, 2)), 12, axis=0)
    # A smooth layer and an unrelated high layer with different timing.
    cut = np.arange(-12, 13)
    def smooth(signal):
        return np.stack([np.convolve(c, np.exp(-cut**2/24), mode="same")
                         for c in signal.T], axis=1)
    low = smooth(low)*.05
    source = low+x
    m = np.roll(low, 31, axis=0)+x
    assert not multiscale_position(m, (source, y), t, rate)["supported"]
    m = x.copy()
    m[t-160:t+160] = y[t-160:t+160]
    assert not multiscale_position(m, (x, y), t, rate)["supported"]
