"""Preserve original choices and both meters on the actual 80 source scenes."""
import hashlib
import json
from pathlib import Path

import pytest

from tools.separated_evidence import COLUMNS, rescore


def _panel():
    path = Path(__file__).parents[1]/"tools"/"pulse-audition-v1.json"
    data = path.read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(data).hexdigest() == (
        "707be70d3fef0e2ab8b679253ce0243e73f03cf35779ae64fe7fc11b2509bd4b")
    panel = json.loads(data)
    assert panel["selector"] == "39f661544c3430339655bc93bc00a4551ad3460d9fe0bc17e5d014637756d7ef"
    assert panel["live"] is False
    return panel


def test_separated_reference_preserves_every_measured_position():
    result = rescore(_panel())
    assert result["count"] == 80
    totals = result["total"]
    assert totals["positions"] == 4480
    assert totals["attacks"] == 3414
    assert totals["quiet"] == 444
    assert totals["ambient"] == 622
    assert totals["methods"]["raw_primary"]["within_250us"] == 2974
    assert totals["methods"]["quick"]["within_250us"] == 3341
    assert totals["methods"]["original"]["within_250us"] == 3353
    assert totals["methods"]["original"]["missing"] == 12
    assert totals["methods"]["first"]["within_250us"] == 3408
    assert totals["methods"]["instrument"] == dict(
        within_250us=3414, same_sample=1742, missing=0, extras=0, ambient_marks=259)
    assert totals["source_review"]["gained"] == 55
    assert totals["first_to_focus"]["counts"] == {"closer": 6, "same": 4474}
    assert totals["old_to_focus"]["preserved"] and not totals["old_to_focus"]["lost"]
    for group, n in zip(result["parts"], (830, 863, 864, 857), strict=True):
        assert group["methods"]["instrument"]["within_250us"] == group["attacks"] == n
        assert group["first_to_focus"]["preserved"]
    for meter, n in (("3", 1465), ("4", 1949)):
        group = result["meters"][meter]
        assert group["methods"]["instrument"]["within_250us"] == group["attacks"] == n


@pytest.mark.parametrize("column", ["expected", "slot", "previous", "original", "kind", "quick",
                                    "instrument", "guide"])
def test_corrupt_rows_cannot_claim_a_win(column):
    bank = _panel()
    row = bank["scenes"][0][-1][0]
    row[COLUMNS.index(column)] = -123456789
    with pytest.raises(ValueError):
        rescore(bank)


def test_wrong_order_incomplete_or_falsely_labelled_live_results():
    bank = _panel()
    bank["scenes"][2:4] = reversed(bank["scenes"][2:4])
    with pytest.raises(ValueError):
        rescore(bank)
    bank = _panel()
    bank["live"] = True
    with pytest.raises(ValueError):
        rescore(bank)
    bank = _panel()
    bank["scenes"].pop()
    with pytest.raises(ValueError):
        rescore(bank)
