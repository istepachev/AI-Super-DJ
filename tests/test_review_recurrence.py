from copy import deepcopy

import pytest

from superdj.review_recurrence import comparison_plan


def sample():
    rows = [dict(guide=4000+6000*i, target=3000+6000*i, slot=i, frame=None)
            for i in range(32)]
    rows[0]["frame"] = 4010
    cells = [dict(slot=i, status="relative", guide=rows[i]["guide"],
                  relative_frame=rows[i]["guide"]+17, spread_samples=1,
                  matches=[dict(peer=0, peer_frame=4010, offsets=[17, 18, 17])])
             for i in (8, 16, 24)]
    return rows, dict(status="measured", cells=cells)


def plan(rows, report):
    return comparison_plan(rows, report, 48000, start=1000, end=194000, stop=193000)


def test_comparison_is_local_and_non_destructive():
    rows, report = sample()
    rows[16]["frame"] = rows[16]["guide"]-100
    before = deepcopy((rows, report))
    out = plan(rows, report)
    assert (rows, report) == before
    assert out["comparison_only"] and not out["audio_verified"]
    assert out["comparison_slots"] == [8, 24]
    assert out["skipped"] == {16: "preserved"}
    assert out["landmarks"] == [(0, 0), (3010, 3000), (51017, 51000),
                                 (98900, 99000), (147017, 147000), (193000, 193000)]


def test_repeated_timing_cannot_be_chained_or_override_locked_cues():
    rows, report = sample()
    rows[8]["locked"] = True
    report["cells"][2]["matches"][0].update(peer=16, peer_frame=rows[16]["guide"]+17)
    assert plan(rows, report)["comparison_slots"] == [16]
    rows[0]["frame"] += 1
    assert plan(rows, report)["comparison_slots"] == []


def test_reject_stale_duplicate_or_ambiguous_measurements():
    rows, report = sample()
    rows[9]["frame"] = rows[9]["guide"]-3300
    assert plan(rows, report)["skipped"] == {8: "spacing"}
    cell = report["cells"][0]
    with pytest.raises(ValueError):
        plan(rows, dict(status="measured", cells=[cell, cell]))
    for key in ("guide", "spread_samples", "relative_frame", "slot"):
        with pytest.raises(ValueError):
            plan(rows, dict(status="measured", cells=[{**cell, key: -1}]))
    cell["matches"][0]["offsets"][2] += 13
    cell["spread_samples"] = 13
    with pytest.raises(ValueError):
        plan(rows, report)
