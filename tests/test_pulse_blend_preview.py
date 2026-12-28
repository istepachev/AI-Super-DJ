"""Direct comparisons for the pre-render overlap stress test."""
import json

import numpy as np
import pytest
from scipy.signal import correlate

from superdj.pulse_blend_preview import (
    _measure, _rank, compare_excerpts, fingerprint_excerpt,
)


def test_all_lags_and_levels_match_independent_time_domain_search():
    rng = np.random.default_rng(81459)
    x, y = rng.normal(size=(2, 10, 1016))
    x[0] = 0
    y[1] = -x[1]
    y[2] = 10*np.roll(x[2], 25)
    y[3] = 10*np.roll(x[3], -24)
    y[4] = 10*np.roll(x[4], -25)
    y[5] = 10*np.roll(x[5], 24)
    probes = list(_measure(x, y))
    for (offset, valid), ratio in zip(probes, (0., .5, 1.)):
        for i, (row, other) in enumerate(zip(x, y)):
            q = row[280:736]
            z = row + ratio*other
            if not np.any(q) or not np.any(z):
                assert not valid[i]
                continue
            cross = correlate(z, q, mode="valid", method="direct")
            window = np.convolve(z*z, np.ones(len(q)), mode="valid")
            scores = cross/np.sqrt((q @ q)*window)
            peak = int(np.argmax(scores))
            assert offset[i] == peak - 280
            secondary = np.max(scores[abs(np.arange(len(scores)) - peak) > 24])
            assert bool(valid[i]) == bool(
                2 < peak < 558 and scores[peak] >= .65 and scores[peak] - secondary >= .02)
    report = compare_excerpts((x, np.ones(10, bool)), (y, np.ones(10, bool)))
    assert report["tail"]["equal"]["shifted"] == [
        dict(beat=3, delay_us=3125), dict(beat=5, delay_us=-3125)]
    assert {4, 6} <= set(report["tail"]["equal"]["on_time"])
    assert 2 in report["tail"]["equal"]["lost"]
    assert 1 not in report["tail"]["distinct"]


def test_status_is_advisory_missing_and_ambiguous_never_promoted():
    x = np.random.default_rng(4).normal(size=(16, 1016))
    y = np.random.default_rng(5).normal(size=x.shape)*8
    seen = np.ones(16, bool)
    seen[0] = False
    x[1] = np.sin(np.arange(1016)*2*np.pi/45)
    before = x.copy(), y.copy()
    report = compare_excerpts((x, seen), (y, ~seen))
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["advisory_only"] and report["tail"]["signal"] == "mask"
    assert report["head"]["signal"] == "small"
    assert report["tail"]["review_masking"] and not report["head"]["review_masking"]
    assert report["tail"]["observations"] == list(range(2, 17))
    assert report["tail"]["distinct"] == list(range(3, 17))
    for view in ("half", "equal"):
        assert report["tail"][view]["lost"] == list(range(3, 17))
    reverse = compare_excerpts((y, ~seen), (x, seen))
    assert reverse["head"] == report["tail"] and reverse["tail"] == report["head"]
    np.testing.assert_array_equal(x, before[0])
    np.testing.assert_array_equal(y, before[1])


@pytest.mark.parametrize("data, label", [
    ((12, 7, 0, 0, 0), "small"), ((8, 8, 4, 2, 3), "mask"),
    ((12, 10, 6, 4, 2), "none"), ((12, 10, 7, 3, 0), "none"),
    ((32, 30, 20, 10, 3), "lag"), ((32, 31, 20, 10, 3), "none"),
])
def test_small_group_and_both_limits(data, label):
    assert _rank(*data) == label


def test_silence_short_clocks_and_invalid_shapes():
    rate = 16000
    x = np.zeros((64000, 2), dtype="f4")
    for n in (1, 2, 10):
        q = np.arange(n+1)*.4
        obs = fingerprint_excerpt(x, rate, q)
        assert obs[0].shape == (n-1, 1016)
        result = compare_excerpts(obs, obs)
        assert result["tail"]["signal"] == "small"
        assert not result["head"]["distinct"]
    with pytest.raises(ValueError):
        fingerprint_excerpt(x, rate, [0., .5, .2])
    with pytest.raises(ValueError):
        fingerprint_excerpt(x[:-2], rate, q)
    with pytest.raises(ValueError):
        compare_excerpts(obs, (obs[0][:-1], obs[1][:-1]))
    with pytest.raises(ValueError):
        compare_excerpts(obs, (obs[0], obs[1].astype(int)))
    x[-1] = np.nan
    with pytest.raises(ValueError):
        fingerprint_excerpt(x, rate, q)


def test_native_clock_with_different_sample_rates():
    for rate in (44100, 48000):
        q = np.arange(25)*.5
        x = np.zeros((12*rate, 2), dtype="f4")
        rng = np.random.default_rng(rate)
        for t in q[1:-1]:
            i = round(t*rate)
            x[i:i+900] = rng.normal(size=(900, 1))
        obs = fingerprint_excerpt(x, rate, q)
        result = compare_excerpts(obs, obs)
        assert result["tail"]["distinct"] == list(range(1, 24))
        assert result["tail"]["signal"] == "none"
        assert result["tail"]["equal"]["on_time"] == list(range(1, 24))


def test_pair_can_split_while_each_side_passes_its_individual_limit():
    wave = np.exp(-.5*((np.arange(1016)-410)/38)**2)
    x = np.tile(wave, (7, 1))
    y = np.stack([np.roll(wave, k) for k in (22, 24, 26, 54, -26, 26, 26)])
    y[-1] = -x[-1]
    a = np.ones(7, bool)
    b = a.copy()
    b[-2] = False
    plain = compare_excerpts((x, a), (y, b))
    full = compare_excerpts((x, a, x), (y, b, y))
    bass = full.pop("paired_bass")
    assert plain == full
    assert bass["review_pair"] and bass["matched"] == [1, 2, 3, 4, 5]
    assert bass["both_on_time"] == [1, 2, 3, 5]
    assert bass["split"] == [
        dict(beat=3, tail_us=1625, head_us=-1625, head_minus_tail_us=-3250),
        dict(beat=5, tail_us=-1625, head_us=1625, head_minus_tail_us=3250),
    ]
    reverse = compare_excerpts((y, b, y), (x, a, x))["paired_bass"]
    assert reverse["split"][0]["head_minus_tail_us"] == 3250
    assert json.loads(json.dumps(bass, allow_nan=False)) == bass


@pytest.mark.parametrize("n", [1, 3])
def test_bass_requires_shared_eligible_front_and_one_valid_shape(n):
    x = np.zeros((24000, 2), dtype="f4")
    q = np.arange(n+1)*.5
    obs = fingerprint_excerpt(x, 16000, q, with_bass=True)
    pair = compare_excerpts(obs, obs)["paired_bass"]
    assert not pair["review_pair"] and not pair["distinct"]
    assert not pair["split"] and not pair["matched"]
    with pytest.raises(ValueError):
        compare_excerpts(obs[:2], obs)
    with pytest.raises(ValueError):
        compare_excerpts(obs, (*obs[:2], np.zeros((n, 1016))))
    with pytest.raises(ValueError):
        fingerprint_excerpt(x, 16000, q, with_bass="yes")
