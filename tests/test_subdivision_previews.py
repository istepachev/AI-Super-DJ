"""Signed dry-run previews must account for every edited and guarded event."""
from copy import deepcopy

import pytest

from tools import benchmark_subdivision_previews as bench


@pytest.fixture(scope="module")
def bank():
    return bench.read_bank()


@pytest.fixture(scope="module")
def lanes(bank):
    return {(n, side): (plan, saved) for n, side, plan, saved in bench.panels(bank)}


def test_complete_dry_pass(bank, lanes):
    report = bench.score(bank, details=True)
    assert len(lanes) == 164 and not report["cleared"] and report["requires_master_readback"]
    assert report["totals"] == dict(lanes=164, locked=3257, contacts=350, affected_lanes=51,
                                     edits=233, restored=0, spectral=6, supplementary=6)
    assert report["subdivisions"] == [75, 38, 78, 42]
    assert len(report["pairs"]) == 38
    assert sum(report["refused"].values()) + len(report["marks"]) == 4849
    assert report["refused"]["input_peak"] == 8
    for _, _, _, _, _, bounds in report["marks"]:
        assert max(map(abs, bounds)) <= 12


def revise(item):
    item["report_sha"] = bench._identity(item["preview"])


@pytest.mark.parametrize("kind", ["authority", "candidate", "clock", "growth", "other",
                                  "join", "level", "no_vote", "excess", "shift",
                                  "rival", "unprotected", "duplicate", "omitted", "contact"])
def test_rejects_bad_evidence_even_after_resigning_its_measurements(lanes, kind):
    plan, saved = deepcopy(next((p, s) for p, s in lanes.values()
                                if s["preview"]["changed"] and s["preview"]["refused"] and p["protected"]))
    report = saved["preview"]
    edit = report["changed"][0]
    if kind == "authority":
        report["cleared"] = True
    if kind == "candidate":
        saved["candidate"] = plan["deck_pcm"]
    if kind == "clock":
        edit["target"] += 1
    if kind == "growth":
        edit["start"] = 0
    if kind == "other":
        edit["after"] = [-100, 0]
    if kind == "join":
        edit["joins"][0]["quality"]["passed"] = False
    if kind == "level":
        report["db"] = .101
    if kind == "no_vote":
        edit["votes"] = []
    if kind == "excess":
        edit["votes"][0][1] = 10000000
    if kind == "shift":
        edit["shift"] += 1
    if kind == "rival":
        edit["witnesses"].append(dict(shift=edit["shift"]+14, order=0, score=.91, gap=.2))
    if kind == "unprotected":
        report["protected"].remove(plan["protected"][0])
    if kind == "duplicate":
        report["changed"].append(edit)
    if kind == "omitted":
        slot, why = report["refused"].pop()
        report["counts"][why] -= 1
    if kind == "contact":
        plan["contacts"].append(edit["target"])
    revise(saved)
    with pytest.raises(ValueError):
        bench.verify(plan, saved)


@pytest.mark.parametrize("key,issue", [("supplementary", "earlier"), ("supplementary", "stationary"),
                                       ("supplementary", "fraction"), ("spectral_before", "omit"),
                                       ("spectral_before", "outlier"), ("spectral_before", "weak")])
def test_extra_views_are_mandatory_when_used(lanes, key, issue):
    plan, saved = deepcopy(next((p, s) for p, s in lanes.values()
                                if any(key in w for w in s["preview"]["changed"])))
    edit = next(w for w in saved["preview"]["changed"] if key in w)
    w = edit[key]
    if issue == "earlier":
        w["before"]["probes"][1][1][0] -= 1
    if issue == "stationary":
        w["after"]["controls"][-1][1][1] = w["after"]["onset"]
    if issue == "fraction":
        w["phase"][0] += 1
    if issue == "omit":
        w["channels"].pop()
    if issue == "outlier":
        w["channels"][1][w["bands"][0]][0][0] += 20
    if issue == "weak":
        w["channels"][0][w["bands"][0]][0][1] = .02
    revise(saved)
    with pytest.raises(ValueError):
        bench.verify(plan, saved)


def test_full_scale_refusal_and_no_partial_deck(lanes):
    plan, saved = deepcopy(lanes[70, "b"])
    assert not bench.verify(plan, saved) and saved["preview"]["full_scale"] == 1
    del saved["preview"]["full_scale"]
    revise(saved)
    with pytest.raises(ValueError):
        bench.verify(plan, saved)


def test_reordered_or_missing_deck_cannot_be_substituted(bank):
    broken = dict(bank, lanes=bank["lanes"][1:])
    with pytest.raises(ValueError, match="Missing"):
        next(bench.panels(broken))
