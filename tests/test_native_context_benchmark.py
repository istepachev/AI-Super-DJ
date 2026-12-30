"""Cross-window agreement has to include the full span, not just its centre."""
from collections import Counter
from copy import deepcopy

import pytest

from tools import benchmark_native_contexts as contexts


def test_historical_four_of_five_and_all_phase_disagreements():
    cases = contexts.read_cases()
    report = contexts.summary(cases)
    assert len(cases) == 29
    assert sum(len(c["crops"]) for c in cases) == 145
    assert all(len({p[0] for p in c["crops"]}) == 5 for c in cases)
    assert report["total"] == Counter(
        positions=5248, old_four=2310, new_four=2429, old_phase=1963, new_phase=2015,
        old_joint=1945, new_joint=2001, same_sample=1687, gained=125, lost=73, moved=157)
    assert [g["new_phase"] for g in report["by_subdivision"]] == [847, 330, 517, 321]
    assert [g["new_joint"] for g in report["by_subdivision"]] == [840, 325, 515, 321]


def test_signature_uses_every_actual_vote_and_phase_trial():
    case = contexts.read_cases()[0]
    packed = deepcopy(case["r16"])
    packed[0][3][0] = 1000000
    with pytest.raises(ValueError):
        contexts.score(case, packed)
    packed = deepcopy(case["r16"])
    entry = next(v for v in packed if v[2])
    entry[5][1] += 25
    with pytest.raises(ValueError):
        contexts.score(case, packed)
    with pytest.raises(ValueError, match="Missing"):
        contexts.summary([case], {})


def test_two_spreads_that_fit_the_medoid_do_not_certify_the_whole_span():
    # A 12-sample band on either side of the centre would allow 24 samples.
    case = dict(clock=[100000, 6100, 6100, 6100], meter=4,
                crops=[[i*100, 160000, "a", "b"] for i in range(5)])
    row = [5, 0, 1, [0, -12, -9, 0, 0], "stable", [0, 12, 0], 0]
    obs = contexts.score(case, [row]*4)
    assert obs == [(0, 5, True, False, 24)]*4
    row[5][1] = -12
    assert contexts.score(case, [row]*4) == [(0, 5, True, True, 12)]*4
