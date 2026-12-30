"""The complete route and the 40 original pins are independently reproducible."""
import json
from collections import Counter

import pytest

from tools import benchmark_subdivision_path as audit
from tools.review_subdivision_path import unpack


def test_all_subdivisions_have_an_explicit_outcome():
    report = audit.score(audit.read_bank(), details=True)
    assert report["cleared"] is False and report["advisory_only"]
    assert report["totals"] == dict(transitions=82, locked=40, probes=75705,
                                    absent=39968, false=0)
    assert report["coverage"] == dict(outside_clip=77, unconfirmed=5916, measured=5047)
    assert report["roles"] == dict(drums=4968, unconfirmed=5916, other=106, bass=50)
    assert report["agreement"] == dict(within_250us=2813, no_isolated_match=1630,
                                      within_3ms=460, no_master_match=95,
                                      over_3ms=48, no_transfer_match=1)
    assert report["nominal"] == dict(within_250us=2798, no_isolated_match=1630,
                                    within_3ms=463, no_master_match=95,
                                    over_3ms=60, no_transfer_match=1)
    assert report["master_grid"] == dict(within_250us=2573, absent=1719,
                                        over_3ms=675, within_3ms=80)
    assert report["pairs"] == dict(unknown=756, within_250us=509, within_3ms=208, over_3ms=14)
    assert sum(report["subdivisions"], Counter()) == report["agreement"]
    assert [v["over_3ms"] for v in report["subdivisions"]] == [12, 9, 14, 13]
    assert [v["within_250us"] for v in report["subdivisions"]] == [1293, 156, 1070, 294]
    assert len(report["exceptions"]) == 5047-2813+756+208+14
    assert all(v["verdict"] != "within_250us" for v in report["exceptions"])


def test_manifest_can_be_reused_without_the_master_measurements(capsys):
    assert audit.run(["--plan", "28", "a"]) == 0
    plan = json.loads(capsys.readouterr().out)
    head, rows, locked = unpack(plan)
    assert plan["schema"] == "subdivision-path-v1" and "points" not in plan
    assert head["rate"] == 44100
    assert 84 in {r["slot"] for r in rows if r["status"] == "measured"}
    assert sorted(locked) == plan["pins"]
    assert all("proof" not in r and "signed" not in r for r in rows)
    with pytest.raises(SystemExit):
        audit.run(["--plan", "83", "b"])


@pytest.mark.parametrize("damage", ["order", "identity", "opponent", "omitted", "pipeline",
                                    "absent", "invented", "clearance", "control"])
def test_any_unscored_slot_or_stale_fingerprint_is_an_error(damage):
    doc = audit.read_bank()
    first = doc["pairs"][0]
    rows = first["lanes"]["a"]
    if damage == "order":
        first["sequence"] = 2
    elif damage == "identity":
        first["pcm"] = "0"*64
    elif damage == "opponent":
        del first["lanes"]["b"]
    elif damage == "omitted":
        rows.pop()
    elif damage == "pipeline":
        doc["pipeline"].pop()
    elif damage == "absent":
        next(v for v in rows if v is not None and v[1][1])[1][1].pop()
    elif damage == "invented":
        rows[rows.index(None)] = next(v for v in rows if v is not None)
    elif damage == "control":
        next(v for v in rows if v is not None)[0][0][2][0] += 1
    else:
        doc["cleared"] = True
    with pytest.raises(ValueError):
        audit.score(doc)
