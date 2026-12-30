"""An outgoing tail is binding only for the pair that actually uses it."""
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

import pytest


def history():
    data = gzip.decompress((Path(__file__).parents[1]/"tools"/"early-decisions-v1.json.gz").read_bytes())
    assert sha256(data).hexdigest() == "d55bd77f8903b6b8f427d322f111dcb9dc75d5ae5447ac7d4b06b36442846a7e"
    record = json.loads(data)
    assert record["schema"] == "early-decisions-v1"
    return record["attempts"]


def test_decision_scope_preserves_future_recipes_and_missing_evidence():
    rows = history()
    assert len(rows) == 608
    assert Counter(row["cohort"] for row in rows) == {"training": 180, "party": 428}
    assert Counter(row["stage"] for row in rows) == dict(
        native=137, stretched=390, local=52, common=1, wave=28)
    for row in rows:
        stretched = row["stage"] == "stretched"
        assert bool(row["tail_fixed"]) == (stretched and row["role"] == "A")
        assert bool(row["next_tail"]) == (stretched and row["role"] == "B")
        for group in row["beats"] + row["windows"]:
            assert group == sorted(set(group)) and all(i >= 0 for i in group)
        assert all(i % 4 == 0 for group in row["windows"] for i in group)
        if row["stage"] == "local":
            assert any(row["windows"]) or max(row["longest"]) > 8
    fixed = Counter(q["tail_fixed"] for q in rows if q["tail_fixed"])
    assert fixed == dict(missing_initial=53, timing=31, missing_primary=25,
                         coverage=8, missing_bass=2, missing_witness=1)
    upcoming = [z for z in rows if z["next_tail"]]
    assert len(upcoming) == 270
    assert sum(r["next_tail"] == "needs_both" for r in upcoming) == 89
    assert sum(r["next_tail"] == "unknown" for r in upcoming) == 3
    assert sum(r["next_tail"] not in ("unknown", "needs_both") for r in upcoming) == 178
    empty = [r for r in upcoming if r["next_tail"] == "coverage"]
    assert len(empty) == 4 and all(r["holes"][1] == [31, 31] for r in empty)


def test_late_wave_includes_signed_ranges_and_exact_sample_clocks():
    wave = [r for r in history() if r["stage"] in ("wave", "common")]
    assert Counter(r["cause"] for r in wave) == dict(
        unknown_blend=15, split=6, off_grid=6, too_few=1, energy=1)
    measured = [r for r in wave if "observed" in r]
    assert len(measured) == 12
    for row in measured:
        m = row["observed"]
        assert m["rate"] in (44100, 48000)
        assert m["sample"] > 0 and m["beat_number"] > 0
        assert m["error_us"] > 3000
        if row["cause"] == "split":
            a, b, x, y = m["range_us"]
            assert a <= b and x <= y and m["lag_us"] is None
            assert max(abs(a-y), abs(b-x)) == pytest.approx(m["error_us"], abs=.002)
        else:
            assert row["cause"] == "off_grid" and m["view"]
            assert abs(m["lag_us"]) == m["error_us"]
