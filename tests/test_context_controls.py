"""Specialist evidence is separate from the historical agreement counters."""
from copy import deepcopy

import pytest

from tools import review_context_controls as proof


@pytest.fixture(scope="module")
def bank():
    return proof.reference()


def test_authenticated_primary_and_secondary_counts(bank):
    cases = proof.contexts.read_cases()
    value = proof.score(cases, bank)
    assert value["advisory_only"] is True
    assert len(cases) == 29 and sum(len(v) for v in bank["packets"].values()) == 145
    fresh = value["native"]
    assert fresh["total"]["positions"] == 5248
    for field, counts in [("new_joint", [834, 325, 516, 322]),
                          ("lost", [12, 3, 1, 0]), ("moved", [12, 0, 2, 1]),
                          ("gained", [4, 3, 2, 1])]:
        assert [row[field] for row in fresh["by_subdivision"]] == counts
    assert fresh["controls"] == {"tested": 2942, "unscored": 9, "alarms": 0}
    assert fresh["review_only"]["repeatable_for_review"] == 35
    assert fresh["layer_counts"]["same_time"] == 651
    extra = value["specialist"]
    assert extra["statuses"] == {"verified": 19}
    assert extra["counts"]["verified_after_omission"] == 9
    assert extra["counts"]["displaced_trials"] == 76
    assert extra["counts"]["displaced_matches"] == 0
    assert extra["counts"]["windows"] == 57
    assert sum(extra["reasons"].values()) == 109


def test_do_not_turn_omissions_into_passes(bank):
    case = proof.contexts.read_cases()[0]
    key = case["key"]
    report = bank["measurements"][key]
    packet = deepcopy(bank["packets"][key][0])
    assert packet["controls"]["unscored"]
    packet["controls"]["unscored"].clear()
    with pytest.raises(ValueError, match="omission"):
        proof._verify_crop(case, report, 0, packet)
    packet = deepcopy(bank["packets"][key][0])
    packet["measured"]["supplement"][0]["trials"].pop()
    with pytest.raises(ValueError, match="challenge"):
        proof._verify_crop(case, report, 0, packet)
    packet["crop"] = 1
    with pytest.raises(ValueError, match="crop"):
        proof._verify_crop(case, report, 0, packet)


def test_same_slot_cannot_supply_extra_votes(bank):
    cases = proof.contexts.read_cases()
    case = next(c for c in cases if c["key"] == "orig4A")
    report = deepcopy(bank["measurements"][case["key"]])
    report["layers"][0][-2].append(0)
    with pytest.raises(ValueError, match="layer"):
        proof._verify_auxiliary(case, report)
    report["cues"].append(report["cues"][0])
    with pytest.raises(ValueError, match="listening"):
        proof._verify_auxiliary(case, report)
