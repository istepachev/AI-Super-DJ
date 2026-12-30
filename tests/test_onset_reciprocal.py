"""Strict stereo reciprocal tests. No forward-only confirmation."""
from copy import deepcopy

import numpy as np
import pytest

from superdj import onset_reciprocal as search
from tools import benchmark_reciprocal as bench


@pytest.fixture(scope="module")
def record():
    x = np.random.default_rng(42).standard_normal((10000, 2))*.005
    x[5000:5130] *= 12
    return search.measure(x, np.roll(x, 94, axis=0), 5000, 5000, 44100)


def test_native_sample_and_real_delays(record):
    assert search.conclude(record) == dict(status="corroborated", samples=[94, 94])
    assert [row["candidate"]-shift for shift, row in record["trials"]] == [94]*5
    assert len(record["controls"]) == 5
    assert [q[0] for q in record["trials"][0][1]["readings"]] == [0, -22, 22, -458, 458]


@pytest.mark.parametrize("change", ["late", "origin", "middle", "mask", "candidate", "stop"])
def test_missing_or_changed_trials_cannot_be_approved(record, change):
    damaged = deepcopy(record)
    centre = damaged["trials"][0][1]
    if change == "late":
        del damaged["controls"]["late"]
    elif change == "origin":
        centre["readings"][1][0] += 1
    elif change == "middle":
        damaged["trials"].pop(2)
    elif change == "mask":
        centre["readings"][2][1]["masks"][0] = True
    elif change == "candidate":
        centre["candidate"] = 93
    else:
        damaged["trials"].pop()
    with pytest.raises(ValueError):
        search.conclude(damaged)


def test_nulls_and_competing_readings_veto_the_same_success(record):
    trial = deepcopy(record)
    origin = trial["trials"][0][1]
    trial["controls"]["late"] = origin["readings"][0][1]
    assert search.conclude(trial) == dict(status="ambiguous", alarms=["late"])
    inconsistent = deepcopy(record)
    inconsistent["trials"][0][1]["independent"].append(82)
    assert search._combine(inconsistent["trials"][0][1], 44100) is None
    assert not search._supported(dict(masks=[120, 120, 120, 1, 0, 0, 0], votes=[0]*13))
    assert search._limits([0, 11], 44100)
    assert not search._limits([0, 12], 44100)


def test_silence_repetition_and_short_edges_are_not_votes():
    x = np.zeros((12000, 2))
    def assess(y, p=6000):
        return search.conclude(search.measure(x, y, p, 6000, 48000))["status"]
    assert assess(x) == "unconfirmed"
    assert assess(x, 5) == "boundary"
    hit = np.random.default_rng(391).normal(0., .1, (240, 2))
    x[6000:6240] = hit
    y = x.copy()
    y[6500:6740] = hit
    assert assess(y) == "unconfirmed"
    with pytest.raises(ValueError):
        assess(x, 6000.)
    y[6000] = np.nan
    with pytest.raises(ValueError):
        assess(y)


def test_displaced_proof_is_not_allowed_to_overrule_an_existing_outlier(record):
    previous = [[[dx, "insufficient", None] for dx in (0, -458, 458, -22, 22)], []]
    assert search.compare(previous, record, 44100)["status"] == "additional"
    previous[0][0][1:] = ["direct", [82, 82]]
    assert search.compare(previous, record, 44100)["status"] == "competing"
    previous[0][0][1:] = ["conflict", None]
    assert search.compare(previous, record, 44100)["status"] == "prior_conflict"
    with pytest.raises(ValueError, match="clock"):
        search.compare(previous, record, 48000)


def test_frozen_crops_and_offline_rejections():
    data = bench.read_bank()
    evaluated = bench.evaluate(data)
    assert evaluated["totals"] == dict(unconfirmed=1714, repeated=237, ambiguous=13,
                                       additional=5, search_boundary=3)
    assert evaluated["roles"] == {"drums": 4, "other": 1}
    assert evaluated["vetoes"] == {"negative": 12, "reverse": 1}
    assert evaluated["failed_at"] == {"0": 1713, "-176": 1}
    assert not any(evaluated[k] for k in ("master_checked", "playback_changed", "cleared"))
    assert [row["result"]["samples"] for row in evaluated["additional"]] == [
        [-10, 0], [0, 6], [-39, -32], [4, 8], [6, 14]]
    assert sum(row["relative_to_plan"] == "within_250us" for row in evaluated["additional"]) == 3
    with pytest.raises(ValueError, match="reordered"):
        bench._proof(iter(data["receipts"][1:]), *data["receipts"][0][:3])
    data["receipts"][0][3][1] = data["receipts"][0][3][0]
    with pytest.raises(ValueError, match="distinct"):
        bench._proof(iter(data["receipts"]), *data["receipts"][0][:3])
