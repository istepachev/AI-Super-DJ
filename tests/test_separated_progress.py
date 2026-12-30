"""Reproduce the full intermediate run, including the independent failures."""
import gzip
import hashlib
import json
from pathlib import Path

import pytest

from tools import separated_evidence as evidence


ROOT = Path(__file__).parents[1]/"tools"
SCORES = {
    "archive": (2, "ba90d8c20afadb35430e77ad2b5fba3ad78a2cb33b2bc02c81634c237551b38a",
                 3414, 3414, 1742, 0, 61, 0),
    "blind": (1, "6026670aa6cc8d4383c3f7d051fe43ee6777cbbceec62207e43d0edcd4187293",
                 2107, 2009, 1061, 16, 55, 1),
    "holdout": (2, "165df25d1a2cec307886f7fd7347f909adb34d8b1c6b0087af75fbc47cc61ff1",
                 1776, 1741, 832, 4, 46, 0),
}


def intermediate(group):
    version, digest, *_ = SCORES[group]
    raw = gzip.decompress((ROOT/f"pulse-separated-{group}-live-v{version}.json.gz").read_bytes())
    assert hashlib.sha256(raw).hexdigest() == digest
    result = json.loads(raw)
    assert result["panel"] == group and result["live"]
    assert result["selector"] == "e6025df087af4ae1369f57e94f44498ea235ad685fcf1f9e4135de51729078f2"
    return result


@pytest.mark.parametrize("group", SCORES)
def test_complete_stereo_and_fresh_layer_pass(group):
    _, _, total, hits, exact, missing, gained, lost = SCORES[group]
    record = intermediate(group)
    results = evidence.rescore(record)
    counts = results["total"]
    votes = counts["methods"]["instrument"]
    assert (counts["attacks"], votes["within_250us"], votes["same_sample"],
            votes["missing"], votes["extras"]) == (total, hits, exact, missing, 0)
    effect = counts["old_to_focus"]
    assert (effect["gained"], effect["lost"]) == (gained, lost)
    assert effect["preserved"] is (group != "blind")
    for key in ("parts", "meters"):
        sets = results[key] if key == "parts" else results[key].values()
        assert sum(v["attacks"] for v in sets) == total
        assert sum(v["methods"]["instrument"]["within_250us"] for v in sets) == hits
    if group == "blind":
        assert effect["counts"]["worse"] == 3
        assert [v["methods"]["instrument"]["within_250us"]
                for v in results["parts"]] == [513, 497, 498, 501]
        return

    prior = json.loads((ROOT/f"pulse-separated-{group}-live-v1.json").read_text("utf-8-sig"))
    column = record["columns"].index("instrument")
    truth = record["columns"].index("expected")
    added = dropped = 0
    for before, after in zip(prior["scenes"], record["scenes"], strict=True):
        assert before[:5] == after[:5]
        for old, new in zip(before[-1], after[-1], strict=True):
            assert old[:truth+1] == new[:truth+1]
            at = old[truth]
            if at is None:
                continue
            earlier, later = [r[column] is not None and abs(r[column]-at) <= 12
                              for r in (old, new)]
            added += later and not earlier
            dropped += earlier and not later
    assert (added, dropped) == ((0 if group == "archive" else 24), 0)
