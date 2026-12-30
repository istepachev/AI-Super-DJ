"""Source-only ordering is distinct from observed stretch failure evidence."""
import copy

import pytest

from superdj.attack_priority import inspection_stages
from tools.benchmark_attack_priority import STAGES, benchmark, read_history


def test_required_views_and_jumps_are_additive_and_leave_every_beat():
    pts = [dict(signed=0., source_shift=.001, jump=0., front_count=0) for _ in range(16)]
    pts[7]["source_shift"] = None
    pts[8]["jump"] = .0031
    pts[9]["jump"] = .003
    pts[10]["signed"] = -.051
    pts[11]["front_count"] = 4
    before = copy.deepcopy(pts)
    result = inspection_stages(pts, list(range(1, 17)))
    groups = result["stages"]
    assert pts == before and list(groups) == list(STAGES)
    assert groups["first"] == [1, 2, 3, 4]
    assert groups["required"] == [12]
    assert groups["offset"] == [11]
    assert groups["extended"] == [5, 6, 7]
    assert groups["jumps"] == [9]
    assert groups["stamped"] == [10, 13, 14, 15, 16]
    assert groups["remaining"] == [8]
    assert sorted(result["order"]) == list(range(1, 17))
    assert result["all_beats_required"] and result["advisory_only"]
    assert not result["output_measured"]


def test_an_invalid_order_cannot_hide_a_position():
    pts = [dict(signed=.01, source_shift=None, front_count=0)] * 3
    for order in [[1, 2], [1, 1, 3], [0, 1, 2], [1, False, 3]]:
        with pytest.raises(ValueError):
            inspection_stages(pts, order)
    for k, v in (("signed", float("inf")), ("front_count", -1), ("front_count", 5)):
        with pytest.raises(ValueError):
            inspection_stages([dict(pts[0], **{k: v})], [1])


def test_recover_november_priorities_without_training_on_outcomes():
    data = read_history()
    assert data["schema"] == 1
    assert len(data["signals"]) == 598
    assert len(data["attempts"]) == 823
    assert sum(p["receipts"] for p in data["groups"]) == 2214
    assert not {"song", "title", "receipt", "filename", "path", "flags",
                "lost", "late", "outcome"}.intersection(data["fields"])
    output = benchmark(data)
    blocks = output["stages"]
    assert output["unique"] == 690
    assert [g["unique"]["sides"] for g in output["groups"]] == [395, 225, 70]
    assert [g["unique"]["stages"]["first"]["affected"] for g in output["groups"]] == [
        2030, 387, 125]
    for k in STAGES:
        assert blocks[k]["positions"] == output["earlier_model_at_equal_cost"][k]["positions"]
    assert (blocks["first"]["positions"], blocks["first"]["missing"]) == (7760, 1628)
    assert blocks["required"]["missing"] == blocks["remaining"]["missing"] == 1862
    assert blocks["required"]["positions"] == 8644
    assert blocks["jumps"]["affected_sides"] == 467
    assert blocks["stamped"]["positions"] == 21190
    assert output["earlier_model_at_equal_cost"]["stamped"]["affected"] == 4956
    end = blocks["remaining"]
    assert end["positions"] == 30350 and end["late"] == 4143
    assert blocks["stamped"]["affected"] == end["affected"] == 5269
