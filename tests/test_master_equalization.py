from copy import deepcopy

import pytest

from tools.benchmark_master_equalization import read_evidence, score, verified
from tools.benchmark_master_readback import read_bank


@pytest.fixture(scope="module")
def bank():
    return read_evidence()


def test_signed_readback_keeps_every_conflict_and_rejects_all_nulls(bank):
    result = score(read_bank(), bank)
    assert not result["live"] and not result["cleared"]
    count = result["counts"]
    assert count["checked"] == 229
    assert count["previously_signed"] == 183
    assert count["different"] == 0
    assert count["late_or_early"] == 38
    assert count["unresolved"] == 37
    assert count["nulls"] == 916 and count["alarms"] == 0
    assert count["new"] == len(result["changes"]) == 9
    for _, _, _, before, after in result["changes"]:
        assert before is None and max(map(abs, after)) <= 1


@pytest.mark.parametrize("attack", ["omit", "null", "sign", "invert", "move", "promote"])
def test_damage_to_evidence_is_detected(bank, attack):
    check = deepcopy(bank["20a52"]["proof"])
    if attack == "omit":
        check["observations"].pop()
    if attack == "null":
        check["negatives"].pop()
    if attack == "sign":
        check["observations"][1]["delta"] *= -1
    if attack == "invert":
        estimate = next(v["probe"] for v in check["observations"] if "equalized" in v["probe"])
        estimate["equalized"][1]["gains"]["gains"][0][0] = -.12
    if attack == "move":
        check["observations"][3]["signed"][0] += 1
    if attack == "promote":
        check = deepcopy(next(v["proof"] for v in bank.values() if v["read"] is None))
        check["stable_range"] = [0, 0]
    with pytest.raises(ValueError):
        verified(check)
