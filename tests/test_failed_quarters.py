"""The complete eight-deck record is an input, never a post-hoc success label."""
from copy import deepcopy

import pytest

from tools.review_failed_quarters import read_cases, read_pairs, summarize


def test_all_86_quarters_and_all_1536_deck_positions_are_accounted_for():
    cases = {s["key"]: s for s in read_cases()}
    rows = read_pairs()
    assert sum(map(len, rows.values())) == 1536
    result = summarize(rows, cases)
    gaps = result["original_gaps"]
    assert gaps == dict(quarters=86, both_missing=17, both_drums=28, both_sounds=51,
                        both_unambiguous=15, deck_gaps=103, drums=58, other=12, no_onset=33,
                        subsequent_stereo_probes=36, subsequent_stereo_passed=26,
                        subsequent_stereo_slots=13)
    assert [s["original_gaps"]["quarters"] for s in result["pairs"]] == [5, 16, 12, 53]
    assert [sum(p["both_drums_by_subdivision"][i] for p in result["pairs"])
            for i in range(4)] == [116, 7, 14, 9]
    no_attack = [v for v in result["decks"] if v["status"] == "no_onset"]
    assert all(not v["sounds"] for v in no_attack)
    assert [x["quarter"] for x in no_attack if x["deck"] == "orig4B"] == [
        *range(1, 18), 19, 20, 53, 54, 55]
    assert [x["quarter"] for x in no_attack if x["deck"] == "orig2B"] == [3, 4, 6, 7, 10, 11, 12]
    assert [x["quarter"] for x in no_attack if x["deck"] == "orig3A"] == [1, 2, 3, 4]
    assert len({(x["deck"], x["slot"]) for x in result["decks"]}) == 103


def test_clock_phase_and_controls_have_to_match():
    cases = {s["key"]: s for s in read_cases()}
    rows = read_pairs()
    for change in (dict(phase="probe_only"), dict(votes=3), dict(project_us=0),
                   dict(guide=0), dict(sounds=[]), dict(rechecks=[[0, "noise", True, 50, None]])):
        bank = deepcopy(rows)
        bank["orig1A"][0].update(change)
        with pytest.raises(ValueError):
            summarize(bank, cases)
