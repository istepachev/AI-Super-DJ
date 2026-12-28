"""Frozen first-listen choices and the complete source revision inventory."""
from __future__ import annotations

import hashlib

import pytest

from tools import benchmark_pulse_choice as choice
from tools import verify_pulse_revisions as history


def test_choice_evidence_and_split_counts():
    bank = choice.read_bank()
    assert len({p["id"] for p in bank}) == len(bank) == 80
    assert all(p["meter"] in (3, 4) and len(p["rows"]) == 16*p["meter"] for p in bank)
    stats = choice.report(bank)
    expected = {
        # scenes, labels, primary, first, exact, no injection on music, marks on music
        "development_full":  (38, 1612, 1418, 1612, 794, 294, 115),
        "development_quick": (38, 1612, 1411, 1599, 778, 294, 114),
        "reserve_full":      (42, 1802, 1556, 1741, 903, 328, 144),
        "reserve_quick":     (42, 1802, 1545, 1742, 897, 328, 142),
    }
    assert stats.keys() == expected.keys()
    for key, baseline in expected.items():
        group = stats[key]
        fields = ("scenes", "attacks", "primary", "first", "exact", "ambient", "ambient_marks")
        assert tuple(group[f] for f in fields) == baseline
        assert group["statuses"] == {"same": group["positions"]}
        assert group["no_regression"] and group["missed_with_candidate"] == 0
        assert (group["negatives"], group["extras"]) == (222, 0)
    reserve = stats["reserve_full"]
    assert [p["first"] for p in reserve["parts"]] == [425, 439, 448, 429]
    assert [p["attacks"] for p in reserve["parts"]] == [439, 459, 458, 446]
    assert len(reserve["review"]) == 61 and reserve["no_candidate"] == 12
    missed = lambda name: {(r["scene"], r["slot"]) for r in stats[name]["review"]}
    full, quick = missed("reserve_full"), missed("reserve_quick")
    assert (len(full-quick), len(quick-full), len(full & quick)) == (3, 2, 58)


def test_choice_uses_only_independent_candidate_evidence():
    row = {"slot": 0, "frame": 123, "reason": "original_stereo"}
    def edit(sample, rate):
        sample["frame"] += 1
        return sample["frame"]
    with pytest.raises(ValueError, match="changed"):
        choice.decision(row, edit)
    assert row["frame"] == 123
    with pytest.raises(ValueError, match="Unmeasured"):
        choice.decision(row, lambda sample, rate: 124)


def test_no_netting_a_regression_against_a_gain():
    panel = dict(id="d", meter=3, tones=True, rows=[
        [90, "kick", {"slot": 0, "frame": 90}, 91],
        [90, "kick", {"slot": 1, "frame": 91}, 90],
    ])
    group = choice.summarize(list(choice.replay([panel], "full")))
    assert group["statuses"] == {"closer": 1, "worse": 1}
    assert group["first"] == 2 and not group["no_regression"]
    assert choice.compare(100, 99, 101, True) == "opposite"
    assert choice.compare(None, None, 100, True) == "extra"
    assert choice.compare(None, None, 100, False) == "review"
    assert choice.compare(100, 98, None, True) == "lost"


def test_frozen_history_and_newline_sensitivity(tmp_path):
    data = history.manifest()
    assert data["base"] == "c95b723838e42b50b76df936dd1ca3ac11a12357"
    assert {name: len(d["modules"]) for name, d in data["stages"].items()} == {
        "r7": 33, "r16": 50, "r34b": 63, "r38": 63, "r158": 64, "r172": 64,
    }
    for name, item in data["stages"].items():
        assert set(item["roots"]) <= item["modules"].keys()
        assert item["patch"] == f"pulse-{name}.patch"
    source = tmp_path / "superdj"
    source.mkdir()
    path = source / "timing.py"
    path.write_bytes(b"pass\r\n\r\n")
    entry = {"modules": {"timing": hashlib.sha256(b"pass\n\n").hexdigest()}}
    assert history.verify_tree(entry, tmp_path) == 1
    path.write_bytes(b"pass\n")
    with pytest.raises(ValueError, match="timing.py"):
        history.verify_tree(entry, tmp_path)
