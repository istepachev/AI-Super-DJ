"""Candidate and counterexample coverage including original and paired clocks."""
from copy import deepcopy

import pytest

from tools import benchmark_subdivision_candidates as bank


@pytest.fixture(scope="module")
def data():
    return bank.read_bank()


@pytest.fixture(scope="module")
def results(data):
    return bank.score(data, detail=True)


def trial(data, n, label="first"):
    pair = next(x for x in data["pairs"] if x["sequence"] == n)
    return next(t for t in pair["trials"] if t["label"] == label)


def test_all_original_attempts_and_controls_remain_visible(results):
    assert not results["cleared"] and not results["playback_changed"]
    assert results["tested"]["transitions"] == 82
    assert results["tested"]["rendered"] == 39
    attempts = results["attempts"]
    initial = [w for w in attempts if w["label"] == "first"]
    assert len(initial) == 39
    assert sum(w["tested"]["interior"] for w in initial) == 233
    assert all(w["tested"]["alarms"] == 0 for w in attempts)
    assert all(not w["flags"] for w in attempts if w["selected"])
    assert {w["sequence"] for w in initial if w["flags"]} == {12, 26, 27, 28, 44, 55, 79}
    assert results["original"]["single"]["within_250us"] == 2813
    assert results["original"]["single"]["over_3ms"] == 48
    assert results["original"]["pair"]["within_250us"] == 509
    assert results["original"]["pair"]["over_3ms"] == 14
    for series in ("original", "selected"):
        value = results[series]
        assert sum(value["single"].values()) == 5047
        assert sum(value["pair"].values()) == 1487
        assert sum(sum(row.values()) for row in value["steps"]) == 5047
    assert results["bright"]["checks"] == 2046
    assert results["bright"]["alarms"] == 0
    assert results["max_selected_level_change_db"] < .5


def test_a_good_single_clock_does_not_clear_the_opposing_channel(results):
    case = next(w for w in results["attempts"] if w["sequence"] == 44 and w["label"] == "first")
    assert ["a", 74, "within_250us"] in case["edits"]
    assert not case["selected"]
    assert {(f["link"], f["slot"]) for f in case["flags"]} == {
        ("pair.isolated", 74), ("pair.master", 74)}


def test_uncertain_results_are_not_used_as_repairs(results):
    case = next(w for w in results["attempts"] if w["sequence"] == 55 and w["label"] == "first")
    assert not case["selected"]
    assert case["flags"] == [dict(link="b.preview", slot=40, reason="no_master_match")]
    assert ["b", 40, "no_master_match"] in case["edits"]
    assert any(v[:3] == [55, "b", 40] for v in results["remaining"])


@pytest.fixture(scope="module")
def panel26():
    n = 26
    lanes, _ = bank.transport.cases()
    prior = {(t["sequence"], s): w for t in bank.bright.read_candidates()
             for s, w in t["revisions"].items()}
    mix = bank.masters.read_bank()[n-1]
    inputs = {(i, side): (plan, row)
              for i, side, plan, row in bank.dry.panels(bank.dry.read_bank()) if i == n}
    _, clock, proof = next(w for w in bank.baseline.plans(bank.baseline.read_bank()) if w[0] == n)
    def judge(item):
        return bank._review_one(n, clock, proof, mix, item, lanes, prior, inputs)
    return judge


def test_two_source_contacts_use_the_frozen_stereo_and_drum_clocks(panel26, data):
    item = trial(data, 26, "dual")
    report = panel26(item)
    assert report["tested"]["dual"] == 1
    assert not report["flags"]
    before = item["revisions"]["b"]["manifest"]["26"]
    after = item["revisions"]["b"]["joint"]["26"]
    assert before["opposing"] == [[0, 1], [0, 1]]
    assert after["delta"] == -6 and after["isolated"] == [6, 6]
    assert after["bright"] == after["phase"]-6
    assert report["plans"]["a"]["master"]["other_pcm"] == item["revisions"]["b"]["after"]
    assert report["plans"]["b"]["master"]["mix_pcm"] == item["mixed"]


@pytest.mark.parametrize("change", ["guard", "relocate", "phase", "copy", "expansion", "opponent",
                                    "decision", "gate", "audio", "input", "match", "new", "model"])
def test_reject_incomplete_or_rewritten_evidence(change, data, panel26):
    item = deepcopy(trial(data, 26, "dual"))
    side = item["revisions"]["b"]
    proof = side["joint"]["26"]
    if change == "guard":
        side["manifest"]["26"]["clock"]["protected"].append(26)
    elif change == "relocate":
        proof["isolated"] = [5, 5]
    elif change == "phase":
        proof["intended"][0] += 1
    elif change == "copy":
        proof["copy"]["deck_start"] += 1
    elif change == "expansion":
        proof["choices"].append(25)
    elif change == "opponent":
        side["manifest"]["26"]["opposing"] = []
    elif change == "decision":
        side["moved"][0][3] += 1
    elif change == "gate":
        item["candidate"]["voice_audit"]["passed"] = False
    elif change == "audio":
        item["original"]["pcm"]["pcm"] = "0"*64
    elif change == "input":
        side["source"] = "0"*64
    elif change == "match":
        item["readback"]["b"][0]["source"] += 1
    elif change == "new":
        item["extra"]["a"].clear()
    else:
        item["diagnostics"]["max_delta"] = 1.e-7
    with pytest.raises(ValueError):
        panel26(item)


def test_adaptive_mid_is_a_mode_and_all_measured_gates_remain_mandatory(data):
    item = deepcopy(trial(data, 65))
    baseline = bank.masters.read_bank()[64]
    assert item["original"]["balanced_mid"] is item["candidate"]["balanced_mid"] is False
    bank.bright.matched_mix(baseline, item)
    with pytest.raises(ValueError):
        bank.bright._check_mix(baseline, item)
    item["candidate"]["balanced_mid"] = True
    with pytest.raises(ValueError):
        bank.bright.matched_mix(baseline, item)
    item["candidate"]["balanced_mid"] = False
    item["candidate"]["energy"]["passed"] = False
    with pytest.raises(ValueError):
        bank.bright.matched_mix(baseline, item)


def test_outlier_ledger_is_not_a_timing_denominator(results):
    assert results["tested"] == dict(transitions=82, rendered=39, variants=48, refused=8,
                                     interior=230, additional=6, dual=4, bright=34,
                                     nulls=28184, alarms=0)
    assert results["retained"] == []
    assert results["decisions"] == dict(original=43, first=31, dual=4, retained=2, fenced=2)
    assert results["selected"]["single"] == dict(within_250us=3063, within_3ms=242,
                                                over_3ms=25, no_isolated_match=1622,
                                                no_master_match=95)
    assert results["selected"]["pair"] == dict(within_250us=623, within_3ms=104,
                                              over_3ms=9, unknown=751)
    assert results["subdivision_edits"] == [73, 38, 77, 42]
    assert [w["over_3ms"] for w in results["selected"]["steps"]] == [11, 3, 6, 5]
    assert [results["bright"].get(k, 0) for k in (
        "exact", "within_250us", "stable", "over_3ms", "nulls")] == [1833, 1993, 2002, 0, 4092]
    assert sum(results["selected"]["single"].values()) == 5047


def test_unbounded_retry_rejected_by_measurements(panel26, data):
    item = deepcopy(trial(data, 26, "dual"))
    item["revisions"]["b"]["constraints"] = dict(protect=[26])
    with pytest.raises(ValueError):
        panel26(item)
