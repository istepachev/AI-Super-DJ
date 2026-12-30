"""Reproduce the full four-panel run with its original frozen selector."""
import gzip
import hashlib
import json
from pathlib import Path

import pytest

from tools import separated_evidence as evidence


ROOT = Path(__file__).parents[1]/"tools"
SCORES = {
    "archive": (3, "c508ee478332c72b8bac33eadf1b2e57aad77e1a3008e3a1c162be548baef9f4",
                  3414, 3414, 1742, 0, 61, 0, 0),
    "blind": (2, "41bb15cb58e9e25f7b8092425e46423fa900f0bc3d8429262c5ac68c08e8d0eb",
                  2107, 2040, 1080, 11, 85, 0, 0),
    "challenge": (1, "fac1de6c140224e6fa1a8f890fc1677b26256d065e6885fc63c74525e84a6322",
                  2621, 2486, 1244, 18, 101, 1, 4),
    "holdout": (3, "cc462cb6aad8cbfdb0784345c8891609f52e9a40c432463bdc5dd7d4ca496b9d",
                  1776, 1746, 834, 3, 51, 0, 0),
}
PARTS = {"archive": [830, 863, 864, 857],
         "blind": [521, 503, 508, 508],
         "challenge": [616, 617, 630, 623],
         "holdout": [415, 443, 434, 454]}


def latest(group):
    version, digest, *_ = SCORES[group]
    raw = gzip.decompress((ROOT / f"pulse-separated-{group}-live-v{version}.json.gz").read_bytes())
    assert hashlib.sha256(raw).hexdigest() == digest
    result = json.loads(raw)
    assert result["panel"] == group and result["live"]
    assert result["selector"] == "864556d05ee6f278bd8af29f52b1ce046f2f92689e9a22b609e146d4be896e6b"
    return result


@pytest.mark.parametrize("group", SCORES)
def test_complete_stereo_and_fresh_layer_pass(group):
    _, _, total, hits, exact, missing, gained, lost, worse = SCORES[group]
    record = latest(group)
    results = evidence.rescore(record)
    counts = results["total"]
    votes = counts["methods"]["instrument"]
    assert (counts["attacks"], votes["within_250us"], votes["same_sample"],
            votes["missing"], votes["extras"]) == (total, hits, exact, missing, 0)
    effect = counts["old_to_focus"]
    assert (effect["gained"], effect["lost"]) == (gained, lost)
    assert effect["counts"].get("worse", 0) == worse
    assert effect["preserved"] is (worse == lost == 0)
    for key in ("parts", "meters"):
        sets = results[key] if key == "parts" else results[key].values()
        assert sum(v["attacks"] for v in sets) == total
        assert sum(v["methods"]["instrument"]["within_250us"] for v in sets) == hits
    assert [v["methods"]["instrument"]["within_250us"] for v in results["parts"]] == PARTS[group]
    assert counts["positions"] == counts["attacks"] + counts["ambient"] + counts["quiet"]


@pytest.mark.parametrize("group,version,added,removed", [
    ("archive", 2, 0, 0),
    ("blind", 1, 31, 0),
    ("holdout", 2, 5, 0),
])
def test_same_source_and_freshly_isolated_percussion(group, version, added, removed):
    record = latest(group)
    path = ROOT / f"pulse-separated-{group}-live-v{version}.json.gz"
    prior = json.loads(gzip.decompress(path.read_bytes()))
    assert prior["columns"] == record["columns"] and prior["selector"] != record["selector"]
    column = record["columns"].index("instrument")
    truth = record["columns"].index("expected")
    gained = lost = 0
    for before, after in zip(prior["scenes"], record["scenes"], strict=True):
        assert before[:5] == after[:5]
        for old, new in zip(before[-1], after[-1], strict=True):
            assert old[:7] == new[:7]
            at = old[truth]
            if at is None:
                continue
            earlier, later = [r[column] is not None and abs(r[column] - at) <= 12
                              for r in (old, new)]
            gained += later and not earlier
            lost += earlier and not later
    assert (gained, lost) == (added, removed)
