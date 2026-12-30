"""An untouched interference model, true shifts and no missing-deck vote."""
import numpy as np
import pytest

from superdj.onset_sum import _parts, _fit, recheck_sum
from superdj.attack_readback import audit


def _mix(rate, lag=20, gain=.06, seed=421):
    rng = np.random.default_rng(seed)
    n = round(rate*.18)
    ref = np.zeros((2*n, 2))
    t = np.arange(round(.018*rate))
    ref[n:n+len(t)] = rng.normal(0, .1, (len(t), 2))*np.exp(-t[:, None]/(.010*rate))
    other = rng.normal(0, .09, ref.shape)
    low, middle, high = np.moveaxis(_parts(other, rate), -1, 0)
    mix = .85*low+.14*middle+.75*high+gain*np.roll(ref, lag, axis=0)
    return ref, mix, other, n, n, rate


def test_flanks_exclude_middle_even_in_the_filter_tails():
    _, mixed, rival, n, _, rate = _mix(48000)
    guard = round(.035*rate)
    changed = mixed.copy()
    changed[n-guard:n+guard+1] += .80
    a = _fit(mixed, rival, rate)
    b = _fit(changed, rival, rate)
    assert a and b
    assert [v[0] for v in a] == [v[0] for v in b]
    assert _fit(mixed, -rival, rate) is None
    assert _fit(mixed, np.zeros_like(mixed), rate) is None


@pytest.mark.parametrize("rate", [44100, 48000])
@pytest.mark.parametrize("lag", [-71, 37])
def test_equalized_competitor_with_wrong_clock_is_measured_not_centered(rate, lag):
    inputs = _mix(rate, lag, .003)
    assert audit(*inputs)["stable_range"] is None
    new = recheck_sum(*inputs)
    assert new["stable_range"] == [lag, lag]
    assert new["advisory_only"]
    assert len(new["observations"]) == 5
    assert all(v["signed"] == [lag, lag] for v in new["observations"])
    assert len(new["negatives"]) == 4
    assert all(span is None for _name, span in new["negatives"])


def test_other_deck_alone_and_silence_never_count_as_an_answer():
    source, mixed, rival, n, _, rate = _mix(44100, gain=0.)
    assert recheck_sum(source, mixed, rival, n, n, rate)["stable_range"] is None
    assert recheck_sum(rival, mixed, rival, n, n, rate)["stable_range"] is None
    assert recheck_sum(np.zeros_like(source), mixed, rival, n, n, rate)["stable_range"] is None
    assert recheck_sum(source, mixed, rival, n, 8, rate)["stable_range"] is None


def test_invalid_audio_is_an_error():
    x, y, z, n, _, rate = _mix(48000)
    with pytest.raises(ValueError):
        recheck_sum(x, y, z[:-1], n, n, rate)
    x[n-1, 0] = np.nan
    with pytest.raises(ValueError):
        recheck_sum(x, y, z, n, n, rate)
