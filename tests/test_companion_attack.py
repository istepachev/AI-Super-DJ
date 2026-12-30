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
