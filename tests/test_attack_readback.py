"""An acoustically hidden transient is not a direct measurement."""
import numpy as np
import pytest

from superdj.attack_readback import _fit, measure


def signal(rate, ratio=.2, slip=0, mode="independent", seed=103, gain=.63):
    n = int(.36*rate)
    c = n//2
    prng = np.random.default_rng(seed)
    t = np.arange(n)/rate-.18
    background = prng.normal(size=(n, 2))*.031
    source = prng.normal(size=(n, 2))*.0002
    head = prng.normal(size=(n, 1))*.076
    source += head*np.exp(-np.maximum(t[:, None], 0)/.007)*(t[:, None] >= 0)*[1., .6]
    if mode == "related":
        background = np.roll(source, 51, axis=0)
    if mode == "quiet":
        background[:] = 0.
    mix = np.roll(source, slip, axis=0)*ratio+background*gain
    mix += prng.normal(size=mix.shape)*.00001
    return source, mix, background, c


@pytest.mark.parametrize("rate", [16000, 32000, 44100, 48000, 96000])
@pytest.mark.parametrize("ms", [-15., -1.5, -.5, 0., .5, 7.])
def test_signed_readback_even_under_the_second_deck(rate, ms):
    slip = round(rate*ms/1000)
    for ratio, expected in ((.075, "masked"), (1., "direct")):
        x, y, b, c = signal(rate, ratio, slip)
        result = measure(x, y, b, c, c, rate)
        assert result["status"] == expected
        assert result["range"] == [slip, slip]
        assert result["advisory_only"]


def test_fit_does_not_depend_on_the_examined_region():
    rate = 48000
    x, y, b, c = signal(rate)
    altered = y.copy()
    altered[c-1600:c+1600] += 200.*x[c-1600:c+1600]
    fits = [[p[0] for p in _fit(a, b, rate)] for a in (y, altered)]
    assert len(fits[0]) == 2 and fits[0] == fits[1]


def test_absent_clashing_and_identical_sources_do_not_supply_evidence():
    rate = 44100
    for seed in range(10):
        x, y, b, c = signal(rate, ratio=0, seed=seed)
        for signal_sum in (y, b, np.zeros_like(y)):
            assert measure(x, signal_sum, b, c, c, rate)["range"] is None
        x, y, b, c = signal(rate, ratio=.91, mode="related", seed=seed)
        result = measure(x, y, b, c, c, rate)
        assert result["range"] is None and result["status"] == "indistinguishable"


def test_reject_out_of_window_invalid_or_partial_clocks():
    rate = 48000
    x, y, b, c = signal(rate, mode="quiet")
    assert measure(x, y, b, 0, c, rate)["status"] == "edge"
    assert measure(x, y, b, c, c, rate)["range"] == [0, 0]
    for args in ((x, y[:-1], b, c, c, rate), (x, y, b, True, c, rate),
                 (x, y, b, c, c, 8000), (x[:, 0], y, b, c, c, rate)):
        with pytest.raises(ValueError):
            measure(*args)
    x[c, 1] = np.nan
    with pytest.raises(ValueError):
        measure(x, y, b, c, c, rate)


@pytest.mark.parametrize("slip", [-33, -22, 0, 29])
def test_clock_repeats_keep_sign_and_test_nulls(slip):
    from superdj.attack_readback import audit

    x, y, b, c = signal(44100, ratio=.125, slip=slip)
    result = audit(x, y, b, c, c, 44100)
    assert result["stable_range"] == [slip, slip]
    assert [z[0] for z in result["trials"]] == [-458, 458, -22, 22]
    assert all(z[-1] == [slip, slip] for z in result["trials"])
    assert len(result["negatives"]) == 2 and not any(z[-1] for z in result["negatives"])
    partial = audit(x, y, b, c, round(44100*.097), 44100)
    assert partial["stable_range"] is None
    assert partial["trials"][0][1:] == ["edge", None]


def test_two_frequencies_with_real_disagreement_stay_open():
    from scipy.signal import butter, sosfiltfilt
    from superdj.attack_readback import _independent_bands, _views, _delay

    sr = 48000
    n = round(.097*sr)
    rng = np.random.default_rng(4331)
    pulse = np.zeros((2*n, 2))
    pulse[n:n+480] = rng.normal(0., .05, (480, 2))
    def select(lo, hi):
        return sosfiltfilt(butter(5, (lo, hi), "bandpass", fs=sr, output="sos"), pulse, axis=0)
    low, high = select(600, 2100), select(5700, 14000)
    x = low+high
    competitor = rng.normal(0, .04, x.shape)
    for lag in (0, 32):
        residual = np.roll(low, lag, axis=0)+high
        mix = competitor+residual*.009
        ref = _views(x, sr)
        data = dict(direct=_delay(ref, _views(mix, sr), n, sr), status="insufficient",
                    range=None, models=[dict(probes=_delay(ref, _views(residual, sr), n, sr))]*2)
        result = _independent_bands(x, mix, competitor, [residual]*2, data, n, sr)
        if lag:
            assert result["status"] == "conflict" and result["range"] is None
        else:
            assert result["status"] == "masked_bands" and result["range"] == [0, 0]
