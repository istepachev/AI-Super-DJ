"""An apparently on-time quarter can contain a delayed band."""
import numpy as np
import pytest
from scipy.signal import butter, sosfiltfilt

from superdj.attack_components import _evidence, _separate, review_components


def broadband(rate, lag, seed=613, *, body_delay=0.):
    rng = np.random.default_rng(seed)
    n = round(rate*.14)
    wave = np.zeros((2*n, 2))
    stop = n+round(rate*.013)
    wave[n:stop] = rng.normal(0., .06, (stop-n, 2))
    lead = sosfiltfilt(butter(5, (4700., min(14500., .45*rate)), "bandpass", fs=rate,
                             output="sos"), wave, axis=0)
    body = sosfiltfilt(butter(5, (770., 2200.), "bandpass", fs=rate,
                             output="sos"), wave, axis=0)
    body = np.roll(body, round(rate*body_delay), axis=0)
    return (lead+body).astype("f"), (lead+np.roll(body, lag, axis=0)).astype("f"), n


@pytest.mark.parametrize("rate, sign, body_delay", [
    (rate, sign, delay) for rate in (32000, 44100, 48000, 96000)
    for sign in (-1, 1) for delay in (0., .0012)
])
def test_signed_split_and_primary_eligibility(rate, sign, body_delay):
    lag = sign*round(rate*.0006)
    src, deck, at = broadband(rate, lag, body_delay=body_delay)
    one, two = src.copy(), deck.copy()
    result, report = review_components(src, deck, [at], [at], rate, {0: [0]})
    assert np.array_equal(src, one) and np.array_equal(deck, two)
    assert report["candidate_only"] and not report["cleared"]
    if sign == -1 and body_delay == 0. and rate in (32000, 48000):
        # Both signed components are measured. In these two fixtures the
        # primary independently fails its 230 us gate. Verify both facts.
        hit, = report["original"]
        assert hit["offset"] is None and hit["method"] == "unobserved"
        assert hit["correlation"] > .99 and hit["matched_offset"] == hit["source_front"]-at
        measured = _evidence(src, deck, hit["source_front"], at+hit["matched_offset"], rate)
        assert _separate(measured, 0, rate)
        assert measured[0]["span"] == [lag, lag]
        assert result is deck and report["refused"] == [dict(index=0, reason="missing_primary")]
        assert not report["transferred"]
        return
    assert not report["refused"]
    change, = report["transferred"]
    assert change["method"] == "native_components" and change["full_window"]
    assert abs(change["shift"])*4000 <= rate
    lower = next(p for p in change["witnesses"] if p["band"] == 0)
    assert lower["span"] == [lag, lag] and lower["both"]
    assert all(v["span"] == [0, 0] for v in report["bands"][0]["bands"])
    guard = round(.033*rate)
    assert np.array_equal(src[at-guard:at+guard], result[at-guard:at+guard])
    assert np.array_equal(deck[:at//3], result[:at//3])
    assert np.array_equal(deck[-at//3:], result[-at//3:])


@pytest.mark.parametrize("lag", [-61, -12, -1, 0, 1, 12, 144])
def test_do_not_turn_a_tie_or_a_separate_event_into_a_split(lag):
    src, deck, at = broadband(48000, lag)
    result, report = review_components(src, deck, [at], [at], 48000, {0: [0]})
    assert result is deck and report["refused"]
    assert not report["transferred"] and not report["cleared"]


def test_reject_protected_manual_neighbours_and_already_displaced_primary():
    x, y, at = broadband(48000, 27)
    plan = [at]
    for marks, avoid, reason in (([0], [0], "protected"), ([0, 185], [], "separate_contacts")):
        result, record = review_components(x, y, plan, plan, 48000, {0: marks}, protected=avoid)
        assert result is y
        assert record["refused"] == [dict(index=0, reason=reason)]
    shifted = np.roll(y, 66, axis=0)
    result, record = review_components(x, shifted, plan, plan, 48000, {0: [0]})
    assert result is shifted and record["refused"][0]["reason"] == "primary_disagreement"
    empty = np.zeros_like(y)
    result, record = review_components(x, empty, plan, plan, 48000, {0: [0]})
    assert result is empty and record["refused"]


def test_each_cluster_requires_a_bilateral_observation_and_a_real_gap():
    x, y, at = broadband(48000, 26)
    facts = _evidence(x, y, at, at, 48000)
    assert _separate(facts, 0, 48000)
    assert not _separate(facts[:2], 0, 48000)
    asymmetric = [dict(p, both=False) if p["band"] == 0 else p for p in facts]
    assert not _separate(asymmetric, 0, 48000)
    no_gap = [dict(p, span=[12, 17]) if p["band"] == 0 else p for p in facts]
    assert not _separate(no_gap, 0, 48000)
    assert _evidence(x, y, 0, at, 48000) == []
