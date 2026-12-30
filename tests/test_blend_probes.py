"""Preflight warnings only count on the right deck and subdivision."""
from collections import Counter
from copy import deepcopy

import pytest

from tools import benchmark_blend_probe as bench


@pytest.fixture(scope="module")
def bank():
    return bench.read_bank(), bench.candidates.read_bank()


@pytest.fixture(scope="module")
def evaluated(bank):
    return bench.evaluate(*bank, detail=True)


def test_archive_keeps_false_positives_as_well_as_detected_objections(evaluated):
    summary = evaluated["attempts"]
    assert evaluated["advisory_only"] and not evaluated["playback_changed"] and not evaluated["cleared"]
    assert len(evaluated["details"]) == 48
    for mode, true, wrong, fully_caught in [
        ("isolated", 6, 0, 4), ("rough", 6, 9, 4), ("boosted", 9, 4, 7),
        ("foreground", 11, 4, 8), ("joint", 11, 12, 8), ("common", 6, 1, 4),
    ]:
        s = summary[mode]
        assert s["attempts"] == 48 and s["rejected"] == 8 and s["events"] == 11
        assert (s["true_events"], s["false_events"], s["caught"]) == (true, wrong, fully_caught)
    assert evaluated["first"]["foreground"]["attempts"] == 39
    assert evaluated["first"]["foreground"]["caught"] == 7
    assert summary["foreground"]["clean"] == 37
    extras = [(t["sequence"], t["attempt"], position) for t in evaluated["details"]
              for position in t["metrics"]["foreground"]["extra"]]
    assert extras == [(28, "first", ("a", 124)), (28, "dual", ("a", 124)),
                      (56, "first", ("a", 9)), (59, "first", ("a", 126))]
    for mode in bench.checks.MODES:
        t = evaluated["controls"][mode]
        assert (t["signals"], t["contacts"], t["probes"], t["nulls"]) == (87, 8088, 80880, 64296)
        assert not t["false_positive"]
        assert t["missing"]+t["located"] == t["contacts"]


def test_ablation_is_not_a_new_reference_label(evaluated):
    trials = evaluated["steps"]
    assert len(trials) == 10 and all(t["applied"] == 8 for t in trials)
    assert max(t["difference"]["peak"] for t in trials) < 1.e-10
    results = {t["sequence"]: t for t in trials if t["item"] == "after" and t["attempt"] == "first"}
    for pos in (12, 27, 55):
        assert len(results[pos]["by_step"]) == 9
        assert results[pos]["by_step"][0] == [0, 0]
        assert results[pos]["foreground"] is None
    assert results[27]["controls"]["prolong"] == [-1, 0]
    assert results[27]["controls"]["without"] is None


def test_wrong_place_same_transition_is_a_miss_and_a_false_alarm():
    tally = Counter()
    got = bench.compare(tally, {("a", 8), ("pair", 8)}, {("a", 54), ("b", 8)})
    assert not got["caught"] and len(got["extra"]) == len(got["missed"]) == 2
    assert tally["missed"] == tally["false_attempts"] == 1
    assert tally["caught"] == 0


@pytest.mark.parametrize("change", ["baseline", "duplicate", "absent", "attempt", "input",
                                    "stage", "digest", "energy", "voice", "flag"])
def test_swapped_or_incomplete_measurements_are_not_comparable(bank, change):
    data, truth = bank
    first = deepcopy(data["trials"][0])
    mutated = dict(data, trials=[first]+data["trials"][1:])
    if change == "baseline":
        mutated["dry"] = "0"*64
    elif change == "duplicate":
        mutated["steps"] = data["steps"]*2
    elif change == "absent":
        del first["probes"]["boosted"]
    elif change == "attempt":
        first["attempt"] = "retained"
    elif change == "input":
        first["clocks"][0] = "0"*64
    elif change == "stage":
        del first["probes"]["foreground"]["after"]
    elif change == "digest":
        first["probes"]["rough"]["after"]["digest"] = "a"*64
    elif change == "energy":
        first["probes"]["boosted"]["before"]["middle"] = 7
    elif change == "voice":
        first["probes"]["foreground"]["after"]["recipe"]["cleared"] = True
    else:
        mutated["cleared"] = True
    with pytest.raises(ValueError):
        bench.evaluate(mutated, truth)
