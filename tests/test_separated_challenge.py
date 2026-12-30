"""Each new backing file, random seed and PCM digest is fixed in advance."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re


def test_challenge_reserves_48_disjoint_beds_and_12_clean_controls():
    base = Path(__file__).resolve().parents[1]/"tools"
    raw = (base/"pulse-holdout-v4.json").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(raw).hexdigest() == "c1f45fe284ed839c82169ea73b834fbe4fb51a72d7786c084537d91bad109cf0"
    records = json.loads(raw)
    beds = [v for v in records if "sha256" in v]
    quiet = [v for v in records if "sha256" not in v]
    assert len(records) == len({v["id"] for v in records}) == 60
    assert len(beds) == len({v["sha256"] for v in beds}) == 48
    assert len({v["mix"] for v in records}) == 60
    assert len({v["config"]["seed"] for v in records}) == 60
    assert all(re.fullmatch("[a-f0-9]{64}", v["mix"]) for v in records)
    for subset in beds, quiet:
        assert Counter(v["config"]["meter"] for v in subset) == {3: len(subset)//2, 4: len(subset)//2}
    assert Counter(v["config"]["mode"] for v in quiet) == {0: 4, 1: 4, 2: 4}
    levels = Counter((v["config"]["noise"], v["config"]["meter"]) for v in beds)
    assert len(levels) == 8 and set(levels.values()) == {6}
    for path in ("pulse-separated-v1.json", "pulse-holdout-v2.json", "pulse-holdout-v3.json"):
        prior = json.loads((base/path).read_text("utf-8-sig"))
        assert not {v["sha256"] for v in beds}.intersection(v.get("sha256") for v in prior)
        assert not {v["config"]["seed"] for v in records}.intersection(
            v["config"]["seed"] for v in prior)
