"""Preserve second-body conflicts, partial interventions and absent replies."""
import copy
from collections import Counter

import numpy as np
import pytest

from tools import review_companion_attack as diag


def _control():
    offset = 17
    return [offset, [offset]*30, [True]*6,
            [None if name in {"reverse", "silence"} else offset+(d if name == "fixed" else 0)
             for name, d in diag.audit.PROBES]]


def test_second_body_has_no_effect_on_existing_ownership(monkeypatch):
    prior = dict(original=-32, instrument=-33, evidence="protected", expected=-31, kind="hat")
    clock = [[0, -32], [6600, 6600]]
    label = ["hold", "12"*32, diag._key(clock)]
    monkeypatch.setattr(diag, "_cases", lambda _: [({"sha256": "34"*32}, label, clock, [prior, {}])])
    data = {"schema": diag.SCHEMA, "anchors": "bank", "panel": "holdout", "rate": diag.RATE,
            "probes": [list(v) for v in diag.audit.PROBES], "items": [[label, [[0, *_control()]]]]}
    panel = dict(panel="holdout", bank="bank")
    result = diag.score(panel, data, detail=True)
    assert result["counts"]["protected"] == result["counts"]["with_competitor"] == 1
    assert result["alternatives"] == {"other_time": 1}
    assert result["controls"] == {"same_sample": 11, "negative": 2, "baseline": 1}
    assert not result["playback_changed"] and not result["approved"]
    assert result["details"][0]["selected"] == -33
    assert prior["instrument"] == -33
    for change in (lambda d: d["items"].pop(), lambda d: d["items"][0][0].pop(),
                   lambda d: d["items"][0][1].append([0, *_control()]),
                   lambda d: d.update(anchors="bad"), lambda d: d["probes"].reverse()):
        copy_data = copy.deepcopy(data)
        change(copy_data)
        with pytest.raises(ValueError):
            diag.score(panel, copy_data)


def test_second_body_not_reconfirmed_by_cropped_or_null_view():
    value, times, rivals, shifts = _control()
    shifts[1], shifts[6], shifts[-1] = None, 1024, 17
    totals = Counter(diag._check(value, times, rivals, shifts, 6000, -2300))
    assert totals["prior_outside"] == totals["different"] == totals["false_alarm"] == 1
    shifts[1] = None
    assert "missing" in diag._check(value, times, rivals, shifts, 6000, None)
    for k in (0, 1, 2, 3, 4):
        args = _control()
        if k == 0:
            args[0] = 100
        elif k == 1:
            args[1][21] += 13
        elif k == 2:
            args[2][4] = "unknown"
        elif k == 3:
            args[3][0] += 1
        else:
            args[3].pop()
        with pytest.raises(ValueError):
            list(diag._check(*args, 6000, None))


def test_unusable_stereo_and_changed_prior_are_rejected():
    audio = np.zeros((13200, 2), "f")
    clock = [[4200, 4196], [9000, None]]
    assert diag.measure(audio, clock) == []
    for bad in (clock[::-1], clock[:1], [[0, 1.5], [2, 3]], [[0, None], [13200, None]]):
        with pytest.raises(ValueError):
            diag.measure(audio, bad)
    with pytest.raises(ValueError):
        diag.measure(audio.astype(float), clock)


def test_all_four_companion_panels_keep_the_rivals_and_absences():
    import gzip
    import hashlib
    import json
    from pathlib import Path

    root = Path(diag.__file__).resolve().parent
    blob = gzip.decompress((root / "pulse-companion-v1.json.gz").read_bytes())
    assert hashlib.sha256(blob).hexdigest() == "d5d9ae68829bc3f4506cf5d8b1bfe1293d0ce32b695323d9d0aef3d33ea0411c"
    counts, controls, kinds = Counter(), Counter(), Counter()
    seen = []
    versions = {"archive": 3, "holdout": 3, "blind": 2, "challenge": 1}
    for record, (group, version) in zip(json.loads(blob), versions.items(), strict=True):
        assert record["panel"] == group
        path = root / f"pulse-separated-{group}-live-v{version}.json.gz"
        panel = diag.evidence.read_json(path)
        result = diag.score(panel, record, detail=True)
        assert not result["approved"] and not result["playback_changed"] and result["advisory_only"]
        for totals, key in zip((counts, controls, kinds), ("counts", "controls", "alternatives"), strict=True):
            totals.update(result[key])
        seen.extend(result["details"])
        wrong = copy.deepcopy(record)
        wrong["items"][0][0][-1] = "f"*64
        with pytest.raises(ValueError):
            diag.score(panel, wrong)
    assert counts == {"cells": 12880,
                      "found": 37,
                      "different": 15,
                      "protected": 8,
                      "with_competitor": 9,
                      "all_controls": 10,
                      "similar": 22}
    assert kinds == {"other_time": 2, "within_250us": 12, "ambient": 1}
    assert controls == {"baseline": 37,
                        "same_sample": 398,
                        "negative": 74,
                        "missing": 6,
                        "prior_outside": 2,
                        "near": 1}
    assert len(seen) == counts["different"]
    signals = {(v["scene"], v["slot"]): v for v in seen}
    for label in (("challenge-bed-13", 54), ("new-music-25", 16)):
        event = signals[label]
        assert event["conflicting_views"] == 6 and abs(event["label_error"]) <= 12
