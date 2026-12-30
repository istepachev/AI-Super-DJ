"""Audit clocks in the actual samples, never add a vote for a phase shift."""
from copy import deepcopy
import json

import numpy as np
import pytest

from superdj.attack_review import compare_crops, inspect_crop
from tools.review_source_pulses import _native


@pytest.fixture(scope="module")
def measured_crops():
    rate = 48000
    guides = np.array([13920, 19680, 25440, 31200])
    starts = guides + [384, -288, 384, -288]
    pcm = np.zeros((48000, 2), dtype="float32")
    for i, t in enumerate(starts):
        wave = np.random.default_rng(i+44).standard_normal(576) * .11
        pcm[t:t+576] = wave[:, None]*[1, -1]
    points = [dict(slot=i, guide=int(g), frame=int(t)-48)
              for i, (g, t) in enumerate(zip(guides, starts))]
    crops = []
    for j in range(5):
        lo = 1000*j
        x = pcm[lo:len(pcm)-200*j]
        y = x.copy()
        y[:, 1] *= .83 + .01*j
        rows = [dict(slot=p["slot"], guide=p["guide"]-lo, frame=p["frame"]-lo,
                     reason="original_stereo") for p in points]
        proof = inspect_crop(x, y, guides-lo, rows, rate, origin=lo, beats_per_bar=3)
        crops.append(json.loads(json.dumps(proof, default=_native, allow_nan=False)))
    return crops, points, starts.tolist()


def compare(crops, points):
    return compare_crops(crops, points, 48000, beats_per_bar=3)


def test_different_crops_have_one_origin_and_two_independent_probes(measured_crops):
    crops, points, starts = measured_crops
    original = deepcopy((crops, points))
    report = compare(crops, points)
    assert (crops, points) == original
    assert report["advisory_only"]
    assert report["per_subdivision"] == [1, 1, 1, 1]
    assert [v["audition_frame"] for v in report["cells"]] == starts
    for i, c in enumerate(report["cells"]):
        assert c["primary"] == starts[i]-48
        assert c["votes"] == list(range(5))
        assert c["bar"] == c["beat"] == 1
        assert c["subdivision"] == i and c["span_samples"] <= 12
        for crop in crops:
            probes = crop["cells"][i]["probes"]
            assert [v["shift"] for v in probes] == [-498, 498]
            assert all(len(v["drum_check"]["rejected_shifts"]) == 4 for v in probes)
    for count in (1, 3, 4):
        early = compare(crops[:count], points)
        assert not any(early["per_subdivision"])
        assert early["counts"] == {"insufficient_contexts": 4}


def test_must_include_first_context_and_reject_a_conflicting_fifth(measured_crops):
    crops, points, starts = deepcopy(measured_crops)
    for i in range(4):
        j = 0 if i == 1 else 4
        crops[j]["cells"][i] = dict(slot=i, guide=points[i]["guide"]-crops[j]["start"],
                                    first=starts[i]+13-crops[j]["start"] if i == 2 else None,
                                    status="protected" if i == 3 else "unchanged")
    ans = compare(crops, points)["cells"]
    assert [p["status"] for p in ans] == ["repeatable_for_review", "not_repeated",
                                          "disagreement", "protected_or_competing"]
    assert [p["audition_frame"] for p in ans] == [starts[0], None, None, None]


@pytest.mark.parametrize("damage", ["shift", "trial", "delay", "origin", "meter",
                                    "duplicate", "guide", "negative", "span", "missing_probe", "order"])
def test_corrupt_proof_does_not_pass(measured_crops, damage):
    crops, points, _ = deepcopy(measured_crops)
    c = crops[3]["cells"][1]
    if damage == "order":
        c["proposal"]["trials"].pop()
    if damage == "missing_probe":
        c["probes"][0]["trials"].pop()
    if damage == "shift":
        c["probes"][1]["shift"] = 0
    if damage == "trial":
        c["source_rechecks"].pop()
    if damage == "delay":
        c["drum_check"]["broadband_delay"]["lag"] = 7
    if damage == "origin":
        crops[1]["start"] += 1
    if damage == "meter":
        crops[1]["beats_per_bar"] = 4
    if damage == "duplicate":
        crops[2] = crops[1]
    if damage == "guide":
        points[2]["guide"] -= 1
    if damage == "negative":
        c["probes"][0]["drum_check"]["rejected_shifts"].pop()
    if damage == "span":
        c["proposal"]["trials"][0] += 13
    with pytest.raises(ValueError):
        compare(crops, points)


def test_short_intro_does_not_get_a_padded_phase_probe():
    grid = np.array([0, 6000, 12000, 18000])
    x = np.zeros((36000, 2), dtype="float32")
    x[6100:6676] = np.random.default_rng(44).standard_normal((576, 1)) * [.11, -.11]
    rows = [dict(slot=i, guide=int(g), reason="original_stereo",
                 frame=6052 if i == 1 else None) for i, g in enumerate(grid)]
    a = inspect_crop(x, x*.9, grid, rows, 48000, origin=0, beats_per_bar=4)
    assert a["cells"][1]["check"] == "insufficient_margin"
    assert all(not c.get("probes") for c in a["cells"])
