"""Two complete source-separation comparisons, before tuning on panel two."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import pytest

from tools.separated_evidence import rescore


ROOT = Path(__file__).parents[1]/"tools"
PANELS = {
    "archive": "3f275e1379aff4ecbf56627d0083ad9db406d06b627bd557479b78bae4305f14",
    "holdout": "be678814bb92bd7e9369b25b2d68d42341a0ef9e6c8c2c87b79cb066fa9210d1",
}


def panel(group):
    raw = (ROOT/f"pulse-separated-{group}-live-v1.json").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(raw).hexdigest() == PANELS[group]
    result = json.loads(raw)
    assert result["panel"] == group and result["live"]
    assert result["selector"] == "39f661544c3430339655bc93bc00a4551ad3460d9fe0bc17e5d014637756d7ef"
    return result


def test_reextracted_calibration_matches_the_frozen_first_pass():
    active = panel("archive")
    baseline = json.loads((ROOT/"pulse-audition-v1.json").read_text("utf-8-sig"))
    assert rescore(active)["total"]["methods"] == rescore(baseline)["total"]["methods"]
    location = active["columns"].index("evidence")
    changed = Counter()
    for scene, frozen in zip(active["scenes"], baseline["scenes"], strict=True):
        assert scene[:4] == frozen[:4] and frozen[4] is None
        for row, prior in zip(scene[5], frozen[5], strict=True):
            assert row[:location] == prior[:location] and row[location+1:] == prior[location+1:]
            if row[location] != prior[location]:
                changed[prior[location], row[location]] += 1
    assert changed == {("source_only", "paired_review"): 40, ("unchanged", "protected"): 9}
    assert all(len(row[4]) == 64 for row in active["scenes"])


def test_second_panel_keeps_unfavourable_results_and_missing_answers():
    result = rescore(panel("holdout"))
    assert result["count"] == 42
    total = result["total"]
    assert total["positions"] == 2352 and total["attacks"] == 1776
    assert (total["quiet"], total["ambient"]) == (222, 354)
    assert total["methods"]["raw_primary"]["within_250us"] == 1567
    assert total["methods"]["quick"]["within_250us"] == 1694
    assert total["methods"]["original"]["within_250us"] == 1695
    assert total["methods"]["instrument"] == dict(
        within_250us=1717, same_sample=820, missing=7, extras=0, ambient_marks=89)
    assert (total["old_to_focus"]["gained"], total["old_to_focus"]["lost"]) == (24, 2)
    assert not total["old_to_focus"]["preserved"]
    assert [(r["attacks"], r["methods"]["instrument"]["within_250us"])
            for r in result["parts"]] == [(424, 410), (450, 434), (441, 427), (461, 446)]
    assert {k: (r["attacks"], r["methods"]["instrument"]["within_250us"])
            for k, r in result["meters"].items()} == {"3": (765, 746), "4": (1011, 971)}


@pytest.mark.parametrize("group", ["archive", "holdout"])
def test_missing_drum_fingerprint_is_not_a_live_trial(group):
    data = panel(group)
    data["scenes"][-1][4] = None
    with pytest.raises(ValueError):
        rescore(data)


def test_reserved_beds_do_not_repeat_any_recording_from_the_first_two_panels():
    raw = (ROOT/"pulse-holdout-v3.json").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(raw).hexdigest() == (
        "8995cfa806b11da6fb515d28d6c9c06f95d73c1c28b60bcd1c0b94860e20a7bd")
    records = json.loads(raw)
    assert len(records) == len({row["id"] for row in records}) == 48
    assert len({row["config"]["seed"] for row in records}) == 48
    assert sum(row["config"]["meter"] == 3 for row in records) == 24
    assert sum(row["config"]["meter"] == 4 for row in records) == 24
    new = {row["sha256"] for row in records if "sha256" in row}
    assert len(new) == 36
    for name in ("pulse-separated-v1.json", "pulse-holdout-v2.json"):
        prior = json.loads((ROOT/name).read_text("utf-8-sig"))
        assert not new.intersection(row.get("sha256") for row in prior)


def test_blind_panel_is_live_only_and_has_the_reserved_digest():
    from tools.benchmark_separated_onsets import BANKS, read_cases, run
    from tools.separated_evidence import compact

    assert len(read_cases("blind")) == 48
    with pytest.raises(SystemExit) as exc:
        run(["--suite", "blind"])
    assert exc.value.code == 2
    data = panel("holdout")
    data.update(panel="blind", live=False, bank=BANKS["blind"][1])
    with pytest.raises(ValueError, match="Incompatible"):
        rescore(data)
    with pytest.raises(ValueError, match="fingerprint"):
        compact(dict(rate=48000, live=True, groups={}), "archive")


def test_later_packaging_cannot_relabel_an_old_run_as_a_new_detector():
    from tools.separated_evidence import compact, COLUMNS, _change_time

    fixed = panel("holdout")
    main = rescore(fixed)
    main["bank"] = fixed["bank"]
    main["scenes"] = []
    for label, meter, tones, pcm, drum, rows in fixed["scenes"]:
        signed = [dict(zip(COLUMNS, line, strict=True)) for line in rows]
        converted = [dict(zip(COLUMNS, _change_time(row, 1), strict=True)) for row in signed]
        main["scenes"].append(dict(scene=label, meter=meter, tones=tones,
                                   stereo=pcm, drums=drum, rows=converted))
    report = dict(rate=48000, live=True, groups={"holdout": main}, selector=fixed["selector"])
    assert compact(report, "holdout") == fixed
