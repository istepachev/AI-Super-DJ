"""Separate preserved offbeats, processing drift and pairwise timing errors."""
import json
from fractions import Fraction

import numpy as np
import pytest

from superdj.attack_displacement import deck_residuals, exact_projection, paired_residuals


def test_native_swing_survives_projection_and_missing_audio_stays_unknown():
    rows = [[0, 100, "observed", True, None], [1000, 997, "rise", True, 0],
            [2000, None, "missing", False, None], [3000, 2999, "raw", False, None]]
    targets = [0, 952, 1900, 2900]
    anchors = [np.array([0, 995, 2000, 4000]), np.array([0, 950, 1900, 3900])]
    phases = exact_projection(rows, targets, anchors)
    assert Fraction(*phases[0]) == Fraction(100*950, 995)
    assert Fraction(*phases[1]) == Fraction(-2) + Fraction(2*950, 1005)
    assert phases[2:] == [None, None]
    observations = [[0, 95, 95, None, True], [1, 974, 22, None, True],
                    [3, 3044, 144, None, False]]
    result = deck_residuals(dict(target_frames=targets, exact_phase=phases), observations, 48000)
    assert result["projected_over_250us"] == [0]
    assert result["observed_over_250us"] == [0, 1]
    assert result["within_half_sample"] == [0]
    assert result["residual_over_250us"] == [1]
    assert result["unknown"] == [2, 3]
    assert json.loads(json.dumps(result, allow_nan=False)) == result


@pytest.mark.parametrize("rate", [16000, 32000, 44100, 48000, 88200, 96000, 192000])
def test_one_fraction_either_side_of_both_limits_even_if_rounding_hides_it(rate):
    # Both displayed numbers round to the same 0.000001 us value.
    f = Fraction(rate, 4000)
    q = Fraction(3*rate, 1000)
    d = Fraction(1, 10**12)
    expected = [f-d, f, f+d, -f-d, q, q+d, -q-d, -q]
    phases = [[t.numerator,t.denominator] for t in expected]
    rows = [[i, i*9000, 0, 0., True] for i in range(len(expected))]
    result = deck_residuals(dict(target_frames=[r[1] for r in rows], exact_phase=phases), rows, rate)
    assert result["residual_over_250us"] == list(range(2, 8))
    assert result["residual_over_3ms"] == [5, 6]
    assert result["rows"][1][6] == result["rows"][2][6] == -250.


def test_pair_difference_is_signed_and_does_not_infer_missing_matches():
    section = dict(exact_phase=[[0, 1], [1, 2], [-3, 2], None], target_frames=[500, 1000, 1500, 2000])
    def measure(x):
        return deck_residuals(section, [[i, section["target_frames"][i]+n, n, 0., True]
                                        for i, n in enumerate(x)], 48000)
    a, b = measure([-7, 5, 10]), measure([6, 5])
    assert not a["residual_over_250us"] and not b["residual_over_250us"]
    combined = paired_residuals(a, b, 48000)
    assert combined["residual_over_250us"] == [0] and combined["unknown"] == [2, 3]
    assert combined["rows"][0][3] == 13
    assert paired_residuals(b, a, 48000)["rows"][0][3] == -13
    assert paired_residuals(a, a, 48000)["residual_over_250us"] == []
    with pytest.raises(ValueError):
        paired_residuals(a, b, 44100)


@pytest.mark.parametrize("change", ["duplicate", "fractional", "shift", "zero", "clock", "beyond"])
def test_corrupt_points_and_false_clocks_fail_closed(change):
    rows = [[1, 20, 0, 0, True]]
    part = dict(target_frames=[0, 20, 40, 60], exact_phase=[[1, 1]]*4)
    if change == "duplicate":
        rows += rows
    if change == "fractional":
        rows[0][1] = 20.0
    if change == "shift":
        rows[0][2] = 1
    if change == "zero":
        part["exact_phase"][1] = [1, 0]
    if change == "clock":
        part["exact_phase"].pop()
    if change == "beyond":
        rows[0][0] = 4
    with pytest.raises(ValueError):
        deck_residuals(part, rows, 48000)
