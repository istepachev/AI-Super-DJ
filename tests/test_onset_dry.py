"""An isolated readback must work when the final mix does not exist yet."""
from copy import deepcopy
from fractions import Fraction
import json

import numpy as np
import pytest
import soundfile as sf

from superdj import onset_dry as early
from superdj import onset_route as route
from tools import review_dry_pair as dry


def example():
    plan = dict(schema="dry-pair-clock-v1", rate=48000)
    rng = np.random.default_rng(349)
    ticks = [0, 6000, 12000, 18000, 24000]
    data = {}
    for key, lag in zip("ab", (151, -8)):
        source = rng.normal(0, .06, (24000, 2)).astype("f")
        deck = np.roll(source, lag, axis=0)
        data[key] = (source, deck)
        plan[key] = dict(source_pcm=dry.pcm_id(source), deck_pcm=dry.pcm_id(deck),
                         source_frames=ticks[:], output_frames=ticks[:], pins=[],
                         cells=[[0, "drums", -3, 0], [6000, "unconfirmed", None, 0],
                                [12000, "drums", 0, 0], [18000, "bass", 50, 0]])
    return plan, data


def test_preflight_has_no_master_or_mixer_dependency(tmp_path, capsys, monkeypatch):
    plan, inputs = example()
    monkeypatch.setattr(route, "follow", lambda *args: pytest.fail("post-mix evidence accessed"))
    args = []
    for side in "ab":
        args += ["--"+side]
        for i, pcm in enumerate(inputs[side]):
            file = tmp_path / (side+str(i)+".wav")
            sf.write(file, pcm, plan["rate"], subtype="FLOAT")
            args += [str(file)]
    spec = tmp_path/"plan.json"
    spec.write_text(json.dumps(plan), encoding="utf-8-sig")
    assert dry.run(args+["--plan", str(spec), "--detail"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert not report["cleared"] and not report["master_checked"] and not report["playback_changed"]
    assert report["clock_sha256"] == dry.identity(plan)
    assert report["observations_sha256"] == dry.identity(report["measurements"])
    assert report["rows"]["a"][0]["verdict"] == "outside_clip"
    assert report["rows"]["a"][1]["verdict"] == "unconfirmed"
    assert report["rows"]["a"][2]["grid_samples"] == [151, 151]
    assert report["rows"]["a"][2]["verdict"] == "over_3ms"
    assert report["rows"]["b_minus_a"][1]["grid_samples"] == [-159, -159]
    assert ["b_minus_a", 2] in report["review"]["over_3ms"]
    assert ["b", 2] not in report["review"]["over_3ms"]
    assert len(report["rows"]["b_minus_a"]) == 2


@pytest.mark.parametrize("rate", [32000, 44100, 48000, 88200, 96000])
@pytest.mark.parametrize("legs", [1, 2])
def test_exact_boundaries_keep_an_explicit_guard_for_future_measurement(rate, legs):
    for sign in (-1, 1):
        for limit, lower, higher in ((1, "within_250us", "within_3ms"),
                                     (12-legs, "within_3ms", "near_3ms"),
                                     (12, "near_3ms", "over_3ms")):
            at = Fraction(limit*rate, 4000)
            assert early._disposition([sign*at], rate, legs) == lower
            assert early._disposition([sign*(at+Fraction(1, 1000))], rate, legs) == higher


@pytest.mark.parametrize("issue", ["rate", "future", "alias", "linked", "same", "pins", "end",
                                   "missing", "order", "unmeasured", "duplicate", "guide"])
def test_stale_readings_and_broken_clocks_are_not_silently_counted(issue):
    bank, inputs = example()
    plan = deepcopy(bank)
    rows = dry.unpack(bank)
    obs = {k: dry.read_side(*inputs[k], plan[k], rows[k], plan["rate"]) for k in "ab"}
    if issue == "rate":
        plan["rate"] = 22050
    if issue == "future":
        plan["a"]["mix_pcm"] = "3"*64
    if issue == "alias":
        plan["a"]["source_pcm"] = plan["b"]["source_pcm"]
    if issue == "linked":
        plan["a"]["deck_pcm"] = plan["b"]["deck_pcm"]
    if issue == "same":
        with pytest.raises(ValueError):
            early.measure(inputs["a"][0], inputs["a"][0], rows["a"], 48000)
        return
    if issue == "pins":
        plan["a"]["pins"] = [3]
    if issue == "end":
        plan["a"]["output_frames"][-1] += 1
    if issue == "missing":
        obs["b"][2] = None
    if issue == "order":
        obs["b"].pop()
    if issue == "unmeasured":
        obs["b"][0] = obs["b"][2]
    if issue == "duplicate":
        plan["a"]["pins"] = [2, 2]
    if issue == "guide":
        obs["a"][2][0][2][0] -= 1
    with pytest.raises(ValueError):
        dry.assemble(plan, obs)


def test_one_missing_probe_means_unknown_never_accepted():
    plan, inputs = example()
    rows = dry.unpack(plan)
    obs = {k: dry.read_side(*inputs[k], plan[k], rows[k], plan["rate"]) for k in "ab"}
    obs["a"][2][0][2][1:] = ["insufficient", None]
    result = dry.assemble(plan, obs)
    assert ["a", 2] in result["review"]["unknown"]
    assert ["b_minus_a", 2] in result["review"]["unknown"]
    changed = inputs["a"][1].copy()
    changed[0] += .001
    with pytest.raises(ValueError, match="Wrong PCM"):
        dry.read_side(inputs["a"][0], changed, plan["a"], rows["a"], 48000)


def test_all_early_positive_alerts_independently_recur_in_the_historical_master():
    from tools import benchmark_dry_pairs as bench
    score = bench.score(bench.baseline.read_bank(), details=True)
    assert not score["cleared"]
    assert score["programme"] == dict(
        digest=bench.PROGRAMME, measured=4893, stable=3388, unknown=1505,
        individual=dict(within_250us=2878, within_3ms=450, near_3ms=12, over_3ms=48, unknown=1505),
        pair=dict(within_250us=552, within_3ms=199, near_3ms=15, over_3ms=14, unknown=670))
    assert score["totals"] == dict(transitions=82, lanes=164, all_slots=11040,
                                   measured=5047, locked=40)
    assert score["individual"] == dict(unconfirmed=5916, outside_clip=77, unknown=1630,
                                       within_250us=2893, within_3ms=464, near_3ms=12, over_3ms=48)
    assert score["pair"] == dict(unknown=707, within_250us=552, within_3ms=199,
                                 near_3ms=15, over_3ms=14)
    assert score["individual_final"]["over_3ms_over_3ms"] == 48
    assert score["pair_final"]["over_3ms_over_3ms"] == 14
    assert score["pair_final"]["near_3ms_unverified"] == 2
    assert len(score["study"]) == 89
    assert all(x["final"] == "over_3ms" for x in score["study"] if x["verdict"] == "over_3ms")
