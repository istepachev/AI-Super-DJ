"""A new leading edge must not displace a competing instrument."""
import numpy as np
import pytest

from superdj.attack_arbitration import conflict


@pytest.mark.parametrize("rate", [32000, 44100, 48000, 96000])
@pytest.mark.parametrize("reverse", [True, False])
def test_two_attacks_need_independent_support_in_more_than_one_body(rate, reverse):
    original, candidate = [round(s*rate) for s in (.05, .08)]
    if reverse:
        original, candidate = candidate, original
    x = np.zeros((rate//5, 2), dtype="float32")
    x[original:original+round(.015*rate)] = [.23, -.09]
    point = dict(frame=candidate, method="spectrum")
    x[candidate:candidate+round(.002*rate)] = [.4, .38]
    initial = conflict(x, rate, original, "multiband", point)
    assert initial["reason"] == "competing_body"
    assert initial["powers"][0] > 1. > initial["powers"][1]
    assert initial["prior"] == original and initial["proposed"] == candidate
    # The long signal is also stronger on the independent shorter measurements.
    x[candidate:candidate+round(.015*rate)] = [.19, -.22]
    assert conflict(x, rate, original, "multiband", point) is None
    assert conflict(x, rate, None, "multiband", point) is None


def test_overlapping_windows_and_separate_tonal_fits_are_not_ranked_by_power():
    pcm = np.zeros((20000, 2), dtype="float32")
    pcm[4000:4200] = 1.e-3
    assert not conflict(pcm, 48000, 4000, "noise_change", dict(frame=3600, method="noise"))
    assert not conflict(pcm, 48000, 4000, "multiband", dict(frame=3000, method="tonal_rise"))
    why = conflict(pcm, 48000, 4000, "multiband", dict(frame=19400, method="noise"))
    assert why["reason"] == "incomplete_body"


def test_reject_weak_adjacent_corner_but_retain_a_precise_distinct_contact():
    pcm = np.random.default_rng(744).normal(size=(20000, 2))*.001
    point = dict(frame=6000, method="curvature")
    veto = conflict(pcm, 48000, 5976, "original_stereo", point)
    assert veto["reason"] == "ambiguous_corner"
    assert len(veto["contrasts"]) == 2
    assert conflict(pcm, 48000, 5975, "original_stereo", point) is None
    pcm[6000] += (.56, -.41)
    assert conflict(pcm, 48000, 5976, "original_stereo", point) is None
