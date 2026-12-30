"""The wider search must remain conditional and preserve every conflict."""
from copy import deepcopy

import pytest

from tools import benchmark_search_boundary as study


@pytest.fixture(scope="module")
def bank():
    return study.baseline.read_bank()


def test_all_actual_endpoints_and_pinned_intent(bank):
    result = study.score(bank, study.reference(), detail=True)
    assert result["totals"] == dict(measured=5047, requested=13, isolated_tried=13,
                                    isolated_agreed=9, master_tried=12, master_agreed=12)
    assert result["results"] == dict(within_250us=9, no_isolated_match=4)
    assert all(v["regular"] == "no_isolated_match" for v in result["cases"])
    for item in result["cases"]:
        if item["supplementary"] == "within_250us":
            assert item["direct"]
            assert item["spans"]["master"] and item["spans"]["isolated"]
        assert not item["cleared"]


def test_a_master_match_alone_cannot_clear_a_conflict(bank):
    evidence = study.reference()
    conflict = next(r for r in evidence["rows"] if r["isolated"]["span"] is None and r["master"])
    conflict["isolated"]["span"] = deepcopy(conflict["master"]["span"])
    with pytest.raises(ValueError, match="overstated"):
        study.score(bank, evidence)
    packets = study.reference()
    packets["rows"].pop(0)
    with pytest.raises(ValueError, match="reordered"):
        study.score(bank, packets)
