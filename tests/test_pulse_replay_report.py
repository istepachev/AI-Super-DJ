"""A signed change in any window survives deduplication and export."""
from copy import deepcopy
import json

import pytest

from tools import pulse_replay_report as audit
from tools.compare_pulse_windows import measurement


def source(role, n):
    guides = list(range(100, 12100, 1000))
    key = measurement("e"*64, 3, role, guides, [None]*12)["binding"]
    item = dict(window=f"w{n:04d}", source_sha256="e"*64, guides=guides, meter=3,
                role=role, lo=100, stop=13000, binding=key)
    old = [None, 4, -5, None, 2]+[None]*7
    bank = dict(window=item["window"], binding=key, track="t1", family="trial", r16=old)
    rows = [dict(guide=t-100, slot=i, reason="empty") for i, t in enumerate(guides)]
    rows[1].update(frame=1004, event=dict(offset=4), reason="rise")
    t = 2967 if n == 1 else 3020
    proof = dict(action="new", frame=t)
    rows[3].update(frame=t, event=dict(offset=t-3000, proof=proof), reason="rise")
    rows[4].update(frame=3998, event=dict(offset=-2), reason="rise")
    rows[5].update(secondary_onsets=[dict(slot=5, frame=5000, action="additional")])
    controls = dict(tested=[[3, t, "waveform", "new"]],
                    alarms=[[3, t, "waveform", "new", -24]],
                    unscored=[[5, 5000, "waveform", "additional", "edge"]])
    other = dict(slot=2, guide=2000, frame=None, kind="competing_instruments",
                 evidence={"bass": 1987, "other": 2000})
    record = dict(window=item["window"], rows=rows, controls=controls,
                  result=audit.extract(item, rows, 13000),
                  accompaniment=[[2, other]], length=13000)
    return bank, item, record


def test_restore_includes_secondary_controls_sign_and_all_subdivisions():
    a, b = source("head", 1), source("tail", 2)
    bank, items, records = zip(a, b)
    delta = audit.report(bank, items, lambda item: records[items.index(item)], "test")
    assert delta["summary"]["total"]["new"] == delta["summary"]["total"]["old"] == 6
    assert delta["summary"]["requires_review"]
    assert [v[4] for v in delta["changes"]] == ["lost", "added", "near"]*2
    assert delta["changes"][0][-1] == "competing_instruments"
    assert delta["changes"][2][2:4] == [2, -2]
    assert delta["unique"]["guides"] == 12
    assert delta["unique"]["lost_from_all_windows"] == 1
    assert delta["unique"]["new_conflict_250us"] == 1
    assert delta["secondary"] == 2
    assert delta["missing"]["accompaniment"] == {"none": 16, "competing_instruments": 2}
    assert delta["controls"]["shifts"] == 8
    assert len(delta["controls"]["alarms"]) == len(delta["controls"]["unscored"]) == 2
    assert audit.restore(bank, json.loads(json.dumps(delta))) == [r["result"] for r in records]
    assert all(v["r16"][4] == 2 for v in bank)
    for pos, value in [(0, "x"), (1, -1), (2, 50), (3, 64), (4, "exact")]:
        broken = deepcopy(delta)
        broken["changes"][0][pos] = value
        with pytest.raises(ValueError):
            audit.restore(bank, broken)


@pytest.mark.parametrize("kind", ["shift", "gap", "double", "kind", "primary", "before", "tag"])
def test_missing_or_unrelated_evidence_fails(kind):
    bank, item, record = source("head", 1)
    if kind == "shift":
        record["controls"]["alarms"][0][-1] = -23
    if kind == "gap":
        record["controls"]["tested"] = []
    if kind == "double":
        record["controls"]["alarms"] *= 2
    if kind == "kind":
        record["accompaniment"][0][1].update(kind="bass", frame=1987)
    if kind == "primary":
        record["accompaniment"][0][0] = 4
    if kind == "before":
        record["result"]["offsets"][1] = 0
    if kind == "tag":
        record["rows"][3]["reason"] = "D:/private"
    with pytest.raises(ValueError):
        audit.report([bank], [item], lambda _: record, "test")
