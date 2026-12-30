"""Independent marks never come from the historical detector or missing votes."""
from collections import Counter
import csv

import numpy as np
import pytest

from tools import listener_review as review
from tools import prepare_listener_review as prep


def test_every_missing_position_and_large_revision_keeps_its_identity():
    bank = review.catalog()
    assert len(bank) == len(prep.fingerprints(bank)) == 62
    aliases = [alias for row in bank for alias in row["aliases"]]
    assert Counter(w[0] for w in aliases) == dict(uncertain=33, reference=16, lost=16, moved=3)
    assert sum(w[0] == "uncertain" and w[1] == "orig4B" for w in aliases) == 22
    assert len({(w["source"], w["centre"]) for w in bank}) == 62
    assert review.score(bank, [dict.fromkeys(range(62))]*2)["events"] == {"incomplete": 62}


def test_only_common_absolute_sample_clocks_count():
    r = review.adjudicate
    a = ("drums", 42350, 42358)
    assert r(a, None) == ("incomplete", None)
    assert r(a, ("bass", *a[1:])) == ("different_roles", None)
    assert r(a, ("drums", 42358, 42362)) == ("drums", [42350, 42362])
    assert r(a, ("drums", 42358, 42363))[0] == "different_times"
    for role in ("absent", "multiple", "uncertain"):
        assert r((role, None, None), (role, None, None)) == (role, None)
    assert review._distance(22, 100, [110, 125]) == "within_250us"
    assert review._distance(23, 100, [110, 125]) == "within_3ms"
    assert review._distance(155, 100, [110, 125]) == "over_3ms"


@pytest.mark.parametrize("record", [
    ["z", "1", "1", "drums"], ["x", "43200", "43199", "other"],
    ["x", "43200", "43200", "uncertain"], ["x", "4.1", "4.2", "bass"],
    ["x", "40123", "40124", "guess"], ["x", "200", "203", "drums"],
])
def test_bad_marks_are_not_inferred(record):
    with pytest.raises(ValueError):
        review.parse([review.HEADER, record], {"x": [0, 1000, "sha"]})


def test_shifted_clips_need_matching_native_samples(tmp_path, monkeypatch):
    bank = [dict(centre=80000, aliases=[["lost", "example", 4, 33, None]])]
    peak = review.MID+720
    block = np.random.default_rng(413).normal(size=(2*peak, 2)).astype("float32")
    key = prep._make(bank, {0: block}, tmp_path)
    digest = prep._pcm_digest(block[peak-24000:peak+24000])
    monkeypatch.setattr(prep, "fingerprints", lambda rows: [digest])
    prep.verify(bank, key, tmp_path)
    answers = []
    for side in "AB":
        label, (i, start, _) = next(iter(key["maps"][side].items()))
        with (tmp_path/side/"marks.csv").open("r", encoding="utf-8-sig", newline="") as stream:
            blank = list(csv.reader(stream, delimiter=";"))
        assert review.parse(blank, key["maps"][side]) == {0: None}
        mark = str(80033-start)
        blank[1] = [label, mark, mark, "drums"]
        answers.append(review.parse(blank, key["maps"][side]))
        with pytest.raises(ValueError):
            review.parse(blank+[blank[1]], key["maps"][side])
    report = review.score(bank, answers)
    assert report["comparisons"] == [["drums", "within_250us", "not_observed", 1]]
    assert not report["cleared"] and not report["playback_changed"]
    key["maps"]["B"][label][1] += 1
    with pytest.raises(ValueError):
        prep.verify(bank, key, tmp_path)
