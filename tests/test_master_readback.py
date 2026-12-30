"""Audit the complete signed evidence, including cases with no readable peak."""
from copy import deepcopy

import pytest

from tools.benchmark_master_readback import cases, read_bank, score, verified_span


@pytest.fixture(scope="module")
def bank():
    return read_bank(), cases()[0]


def test_both_published_masters_and_every_control(bank):
    pairs, lanes = bank
    result = score(pairs, lanes, details=True)
    assert not result["live"] and not result["cleared"]
    assert result["pairs"] == 82 and result["files"] == 2
    assert [i+1 for i, t in enumerate(pairs) if not any(
        z["records"] for z in t["lanes"].values())] == [5, 14, 15, 66, 80, 81]
    assert pairs[36]["start"] == 0 and pairs[35]["file"] != pairs[36]["file"]
    assert result["counts"] == dict(
        no_measured_front=6, checks=2046, isolated=2045, raw=1445,
        nulls=4092, alarms=0, shifted=8039, direct=1473, stable=2000,
        within_250us=1962, over_3ms=2, exact=1806, masked=507, unstable=46,
        deck_reference=24, masked_bands=20)
    assert [(p["checks"], p["stable"], p["within_250us"]) for p in result["by_division"]] == [
        (938, 913, 898), (96, 93, 92), (822, 807, 790), (190, 187, 182)]
    assert len(result["flags"]) == 2046-1962
    assert [p[:3] for p in result["flags"] if p[-1] and max(map(abs, p[-1]))*1000 > 3*44100] == [
        [28, "a", 84], [43, "b", 34]]


@pytest.mark.parametrize("reason", ["missing", "null", "direction", "disagree", "hidden"])
def test_stability_cannot_survive_failed_controls(bank, reason):
    study = deepcopy(next(p["study"] for pair in bank[0] for track in pair["lanes"].values()
                          for p in track["records"] if p["study"]["stable_range"] == [0, 0]))
    if reason == "missing":
        study["trials"].pop()
    if reason == "null":
        study["negatives"][0] = ["direct", [0, 0]]
    if reason == "direction":
        study["trials"][0][0] *= -1
    if reason == "disagree":
        study["trials"][2][2] = [12, 12]
    if reason == "hidden":
        study["negatives"].pop()
    with pytest.raises(ValueError):
        verified_span(study, 44100)


@pytest.mark.parametrize("reason", ["target", "clock", "source", "dropping", "neighbour", "offset"])
def test_refuse_a_different_clock_even_one_sample_away(bank, reason):
    pairs, lanes = bank
    altered = deepcopy(pairs[:2])
    track = altered[0]["lanes"]["a"]
    if reason == "target":
        track["records"][0]["target"] += 1
    if reason == "source":
        track["records"][0]["source"] -= 1
    if reason == "clock":
        track["output_frames"][1] -= 1
    if reason == "dropping":
        track["records"].pop()
    if reason == "neighbour":
        altered[1]["start"] = altered[0]["start"]
    if reason == "offset":
        track["records"][0]["isolated"][1] = [4000, 4000]
    with pytest.raises(ValueError):
        score(altered, lanes[:4])
