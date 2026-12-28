"""Acceptance tests for the portable timing benchmark, without private audio."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy

import numpy as np
import pytest

from tools import benchmark_source_pulses as bench


def test_fixed_panel_counts_and_signed_errors():
    cases = bench.read_bank()
    assert len({c["id"] for c in cases}) == len(cases) == 396
    assert len({c["config"]["seed"] for c in cases}) == 396
    assert Counter(c["bed"] for c in cases if "bed" in c) == {
        f"b{i:02d}": 6 for i in range(1, 27)
    }
    for case in cases:
        hz = case["config"].get("rate", 48000)
        assert len(case["residuals"]) == 16 * case["config"]["meter"]
        assert all(t is None or abs(t)*4000 <= hz for t in case["residuals"])
    for family, count, hits, exact, empty in [
        ("tones", 240, 9000, 8242, 4440), ("bed", 156, 6999, 5711, 1737)
    ]:
        selected = [c for c in cases if c["id"].startswith(family + "-")]
        assert len(selected) == count
        errors = [t for c in selected for t in c["residuals"]]
        assert (len(errors), errors.count(0), errors.count(None)) == (hits+empty, exact, empty)


@pytest.mark.parametrize("index", [0, 26, 47, 156])
def test_known_hits_all_subdivisions(index):
    case = bench.read_bank()[index]
    measurements = bench.run_case(case)
    assert bench.summarize(measurements)["passed"]
    for part in range(4):
        stats = bench.summarize(measurements[part::4])
        assert stats["passed"] and stats["attacks"] > 0


def test_fractional_sample_limits_misses_false_detections_and_regressions():
    case = {"id": "test", "config": {"rate": 48000},
            "residuals": [12, -12, 12, 0, 0, 2, 2, None, None]}
    frames = [112, 88, 113, 101, None, 99, 98, None, 99]
    labels = [[k, 90, 100 if k < 7 else None, 1] for k in range(len(frames))]
    found = [dict(slot=k, guide=90, frame=f) for k, f in enumerate(frames)]
    result = bench.compare(case, labels, found)
    assert [v["result"] for v in result] == [
        "same", "same", "outside", "worse", "miss", "better", "opposite", "quiet", "extra"]
    assert bench.summarize(result[:2])["passed"]
    assert not bench.summarize(result)["passed"]
    assert not bench.summarize([])["passed"]
    for j in (2, 3, 4, 6, 8):
        assert not bench.summarize([result[j]])["passed"]
    case["config"]["rate"] = 44100
    assert bench.compare(case, labels, found)[0]["result"] == "outside"
    found[0]["frame"] = 111
    assert bench.compare(case, labels, found)[0]["result"] == "better"


def test_label_change_reference_mismatch_and_empty_local_inputs(tmp_path):
    cases = bench.read_bank()
    wrong = deepcopy(cases[0])
    wrong["config"]["seed"] += 1
    with pytest.raises(ValueError, match="reference frames"):
        bench.fixture(wrong)
    dummy = tmp_path / "changed.json"
    dummy.write_bytes(bench.BANK.read_bytes()+b" ")
    with pytest.raises(ValueError, match="changed"):
        bench.read_bank(dummy)
    local = cases[-1]
    with pytest.raises(ValueError, match="local stereo"):
        bench.fixture(local)
    with pytest.raises(ValueError, match="input PCM"):
        bench.fixture(local, np.full((576000, 2), .125, dtype=np.float32))
    with pytest.raises(ValueError, match="Missing private"):
        list(bench.replay([local], {}))
    with pytest.raises(SystemExit) as missing:
        bench.run(["--suite", "all"])
    assert missing.value.code == 2
    with pytest.raises(SystemExit) as empty:
        bench.run(["--case", "does-not-exist"])
    assert empty.value.code == 2


def test_no_label_rescue_and_no_implicit_remapping():
    case = {"id": "x", "config": {}, "residuals": [0, 0]}
    labels = [[0, 91, 100, "kick"], [1, 151, 160, "hat"]]
    rows = [dict(slot=0, guide=91, frame=None, secondary_onsets=[dict(frame=100)]),
            dict(slot=1, guide=151, frame=160)]
    assert bench.compare(case, labels, rows)[0]["result"] == "miss"
    with pytest.raises(ValueError):
        bench.compare(case, labels, rows[:1])
    with pytest.raises(ValueError, match="Position changed"):
        bench.compare(case, labels, rows[::-1])
    for bad in (True, 100.5, "100"):
        rows[0]["frame"] = bad
        with pytest.raises(ValueError, match="integer sample"):
            bench.compare(case, labels, rows)
