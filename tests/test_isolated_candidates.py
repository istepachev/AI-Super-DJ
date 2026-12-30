"""An accepted pre-mix check alone cannot certify a later render."""
from copy import deepcopy

import pytest

from tools import benchmark_isolated_candidates as replay


@pytest.fixture(scope="module")
def bank():
    return replay.candidates.read_bank()


def test_independent_assessment_covers_every_attempt(bank):
    measured = replay.score(bank, detail=True)
    assert not measured["cleared"] and measured["advisory_only"]
    assert measured["attempts"] == dict(early=4, post_only=4, unchallenged=40)
    assert measured["first"] == dict(early=4, post_only=3, unchallenged=32)
    rows = measured["details"]
    assert len(rows) == 48
    assert {w["sequence"] for w in rows if w["dry"]} == {26, 28, 44, 79}
    assert {w["sequence"] for w in rows if w["verdict"] == "post_only"} == {12, 27, 55}
    pair = next(w for w in rows if w["sequence"] == 44 and w["attempt"] == "first")
    assert [w["link"] for w in pair["dry"]] == ["pair.isolated"]
    assert all(not w["dry"] and not w["full"] for w in rows if w["selected"])


def test_dry_result_has_no_mix_dependency(bank):
    case = next(w for w in bank["pairs"] if w["sequence"] == 26)
    clean = deepcopy(case)
    for trial in clean["trials"]:
        for name in set(trial) - {"routes", "revisions", "label"}:
            del trial[name]
        for rows in trial["routes"].values():
            for record in rows:
                if record:
                    record[1:] = [None, None]
    early = list(replay.trials(dict(pairs=[clean])))
    assert [label for _, label, *_ in early] == ["first", "dual"]
    assert [bool(w[-1]) for w in early] == [True, False]
    assert all(w[2]["schema"] == "dry-pair-clock-v1" for w in early)
    assert not any("mix_pcm" in w[2][s] for w in early for s in "ab")


def test_change_to_isolated_identity_fails_before_post_evaluation(bank):
    row = deepcopy(bank["pairs"][0])
    edited = next(iter(row["trials"][0]["revisions"].values()))
    edited["after"] = "0"*64
    with pytest.raises(ValueError, match="Independent isolated"):
        replay.score(dict(pairs=[row]))


def test_cannot_compare_different_native_clocks(bank):
    _, _, plan, _, _ = next(replay.trials(bank))
    altered = deepcopy(plan)
    altered["a"]["source_pcm"] = "0"*64
    with pytest.raises(ValueError, match="Changed source"):
        replay.compare(plan, altered, {}, {})
