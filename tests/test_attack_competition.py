"""An early warning means listen, even for an already accepted geometry."""
from copy import deepcopy

import numpy as np
import pytest

from superdj.attack_competition import bass_rows, bass_stress, inspection_priority
from tools.benchmark_preflight_history import benchmark, read_history


def test_signed_split_and_persistent_lag_are_independent():
    a = {1: [0, None, -12], 2: [0, 25, 26], 3: [0, -25, 25],
         4: [None, -35, -44], 5: [0, 24, 25], 6: [0, 1, -12]}
    b = {1: [0, 4, 13], 2: [0, -27, -28], 6: [0, 0, 12]}
    first = bass_stress(a, b)
    assert first["paired_split"] == [
        dict(beat=1, tail_us=-1500, head_us=1625, head_minus_tail_us=3125)]
    assert first["repeated_drift"] == [
        dict(beat=2, role="tail", half_us=3125, equal_us=3250),
        dict(beat=2, role="head", half_us=-3375, equal_us=-3500)]
    assert first["inspect_beats"] == [1, 2]
    assert bass_stress(b, a)["paired_split"][0]["head_minus_tail_us"] == -3125
    hints = [dict(priority="normal"), dict(priority="normal")]
    competition = dict(tail=dict(signal="none"), head=dict(signal="small"))
    late = inspection_priority(hints, competition, first)
    assert late["queue"] == "second" and late["all_checks_required"]
    assert inspection_priority(hints, competition, first, bass_gap=True)["queue"] == "first"
    assert inspection_priority(hints, competition, bass_stress({}, {}))["queue"] == "ordinary"


def test_exclude_ineligible_rows_and_preserve_unmatched_trials():
    valid = np.array([True, False, True])
    obs = [(np.array([0, 1, 0]), valid), (np.array([26, 13, 30]), ~valid),
           (np.array([24, 13, 33]), valid)]
    assert bass_rows(valid, obs) == {1: [0, None, 24], 3: [0, None, 33]}
    with pytest.raises(ValueError):
        bass_rows(valid[:-1], obs)
    with pytest.raises(ValueError):
        bass_rows(valid, obs[:2])


@pytest.mark.parametrize("bad", [{1: [0, False, 2]}, {0: [0, 1, 2]},
                                 {2: [0, 1, 277.1]}, {2: [0, 1, 278]},
                                 {True: [0, 1, 2]}, {2: [None, None]}])
def test_bad_delays_cannot_silently_become_observations(bad):
    with pytest.raises(ValueError):
        bass_stress({}, bad)


def test_archive_replay_keeps_collisions_and_unfavourable_controls():
    archive = read_history()
    report = benchmark(archive)
    assert (report["attempts"], report["geometries"], report["mixed_outcomes"]) == (325, 263, 4)
    for name, n, before, now in [
        ("late/refused", 29, 20, 22), ("hold/refused", 17, 16, 17),
        ("hold/accepted", 121, 50, 55), ("ladder/refused", 53, 43, 45),
        ("ladder/accepted", 25, 7, 8),
    ]:
        row = report["cohorts"][name]
        assert (row["attempts"], row["first"], row["review"]) == (n, before, now)
    other = deepcopy(archive)
    other["cases"].reverse()
    assert benchmark(other) == report
    other["pairs"][other["cases"][0][0]]["stress"][0]["values"][1].append([])
    with pytest.raises(ValueError):
        benchmark(other)
