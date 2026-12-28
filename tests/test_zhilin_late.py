import numpy as np
from superdj.compact import arrange_sync
from superdj.planner import plan_tracks
from superdj.zhilin_late import locate, from_structure
from test_new_workflow import record


def fixture():
    rows = [record(name, 490) for name in "abc"]
    for row in rows:
        row["structure"] = [
            {"time": t, "energy": 1. if 20 < t < 185 or 317 < t < 423 else .38,
             "tonal_activity_proxy": .8 if t < 426 else 0.}
            for t in row["downbeats"]]
    plan = plan_tracks(rows, mode="fixed")
    plan["mixing_preferences"] = {"duration_budget_basis": "chapter interval"}
    return plan, rows


def test_reprise_before_transfer_instead_of_introduction():
    plan, rows = fixture()
    chosen = arrange_sync(plan, rows, zhilin=True)
    mid = chosen["sections"]["b"]
    phrase = mid["late_phrase"]
    assert phrase["peak_in_solo"] and 340 < phrase["peak_seconds"] < 425
    assert phrase["transition_start_seconds"] > 400
    assert 120 <= mid["predicted_solo_seconds"] < mid["predicted_play_seconds"] <= 300
    assert 180 <= mid["predicted_chapter_seconds"] <= 240
    assert mid["start"] > 120
    assert "sections" not in plan
    assert "late_phrase" not in arrange_sync(plan, rows)["sections"]["b"]


def test_hard_cues_override_late_preference():
    plan, rows = fixture()
    plan["edges"][0]["cue_locks"] = {"incoming_start_seconds": .25}
    plan["edges"][1]["cue_locks"] = {"outgoing_end_seconds": 274.25}
    mid = arrange_sync(plan, rows, zhilin=True)["sections"]["b"]
    assert (mid["start"], mid["end"]) == (.25, 274.25)
    assert not mid["late_phrase"]["peak_in_solo"]


def test_silent_ending_does_not_create_an_artificial_peak():
    t = np.arange(480.)
    assert locate(t, np.ones_like(t), 480) is None
    assert locate(t, (t < 220).astype(float), 480) is None
    assert from_structure({"duration": 190, "structure": []}) is None


def test_peak_is_followed_by_a_sustained_drop():
    t = np.arange(0., 500., .1)
    y = np.where((t > 320) & (t < 420), .9, .4)
    y[(t > 390) & (t < 391)] = .1
    y[(t >= 340) & (t < 345)] = 1.
    phrase = locate(t, y, 500)
    assert 340 <= phrase.peak < 345 and 419 <= phrase.retreat < 424
    assert phrase.cost(240., 422., 500.) < phrase.cost(100., 305., 500.)
    assert phrase.cost(240., 422., 500.) < phrase.cost(240., 491., 500.)


def test_short_radio_cut_retains_real_source_and_a_useful_solo():
    plan, rows = fixture()
    rows[1] = record("b", 186)
    mid = arrange_sync(plan, rows, zhilin=True)["sections"]["b"]
    assert mid["start"] < 4 and mid["end"] > 182
    assert mid["predicted_solo_seconds"] >= 120
    assert mid["late_phrase"] is None
