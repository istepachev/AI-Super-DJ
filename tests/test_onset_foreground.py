"""An arrangement stress test must not grant final approval or use a saved mix."""
from copy import deepcopy

import numpy as np
import pytest
import soundfile as sf

from superdj import onset_foreground as screen
from tools import review_blend_probe as cli
from tools.review_deck_transport import pcm_id


def scene():
    rate = 32000
    stamps = list(range(0, 32*4000+1, 4000))
    n = stamps[-1]
    audio = np.random.default_rng(411).normal(0., .045, size=(2, n, 2)).astype("float32")
    plan = dict(schema="dry-pair-clock-v1", rate=rate)
    for s, signal in zip("ab", audio):
        signal[48000:48080] *= 3.
        key = pcm_id(signal)
        plan[s] = dict(source_pcm=key, deck_pcm=key,
                       cells=[[f, "drums", 0, 0] if i == 12 else [f, "unconfirmed", None, 0]
                              for i, f in enumerate(stamps[:-1])],
                       source_frames=stamps.copy(), output_frames=stamps.copy(), pins=[])
    return rate, audio, plan


def test_foreground_is_explicit_and_never_uses_a_competing_entry():
    rate, (a, b), plan = scene()
    stamps = plan["a"]["output_frames"]
    va = a*.6
    vb = np.zeros_like(va)
    without, basic = screen.probe(a, b, stamps, rate)
    assert basic["retention"] == 0. and not basic["foreground"]
    version, test = screen.probe(a, b, stamps, rate, voices=(va, vb))
    assert test["retention"] == .68 and .16 <= test["taper"] <= .38
    assert np.array_equal(version[[0, -1]], without[[0, -1]])
    assert not np.array_equal(version, without)
    for voices in ((va, b*.4), (vb, vb)):
        _, negative = screen.probe(a, b, stamps, rate, voices=voices)
        assert not negative["retention"] and negative["taper"] is None
        assert not negative["cleared"] and not negative["playback_changed"]


@pytest.mark.parametrize("fraction", [True, -1., 1.1, np.inf, np.nan])
def test_bad_retention_cannot_influence_comparison(fraction):
    rate, (a, b), plan = scene()
    with pytest.raises(ValueError):
        screen.probe(a, b, plan["a"]["output_frames"], rate, retention=fraction)


def test_wrong_length_layer_or_shifted_anchors_are_rejected():
    rate, (a, b), plan = scene()
    with pytest.raises(ValueError):
        screen.probe(a, b, plan["a"]["output_frames"], rate, voices=(a, b[:-1]))
    changed = deepcopy(plan)
    changed["b"]["cells"][12][2] = 3
    with pytest.raises(ValueError, match="Different source"):
        cli._check_plans(plan, changed)
    with pytest.raises(ValueError, match="both foreground"):
        cli.compare(plan, plan, {}, required={}, voices=(None, ("a", "b")))


@pytest.mark.parametrize("strength", [None, 0, 4, 8])
def test_blind_dry_inputs_predict_an_induced_delay(tmp_path, strength):
    rate, audio, first = scene()
    second = deepcopy(first)
    files = {}
    for s, x in zip("ab", audio):
        revised = np.roll(x, 120, axis=0) if s == "a" else x.copy()
        files[s] = [tmp_path/f"{s}-{i}.wav" for i in range(3)]
        for p, sample in zip(files[s], (x, x, revised)):
            sf.write(p, sample, rate, subtype="FLOAT")
        second[s]["deck_pcm"] = pcm_id(revised)
    report = cli.compare(first, second, files, required=dict(a=[12], b=[]), detail=True,
                         middle_step=strength)
    if strength is not None:
        for item in (report["before"], report["after"]):
            assert item["middle_step"] == strength and item["balanced"] == bool(strength)
            assert item["forced"] and not item["foreground"]
    assert report["master_checked"] is report["playback_changed"] is report["cleared"] is False
    assert report["before"]["probe_pcm"] != report["after"]["probe_pcm"]
    assert {ob["link"] for ob in report["concerns"]} >= {"a.isolated", "a.edit", "pair.isolated"}
    assert report["concerns"] and all(ob["slot"] == 12 for ob in report["concerns"])
    assert report["proposed"]["a"][0] is None
    clock = {s: dict(first[s], rate=rate) for s in "ab"}
    for selection in ([12, 12], [-1], [1]):
        with pytest.raises(ValueError):
            screen.compare(clock, report["original"], report["proposed"],
                           required=dict(a=selection, b=[]))


@pytest.mark.parametrize("level", [True, -1, 9, .25, "1"])
def test_middle_step_requires_only_isolated_decks(level):
    _, _, plan = scene()
    with pytest.raises(ValueError, match="Invalid middle"):
        cli.compare(plan, plan, {}, required={}, middle_step=level)
    with pytest.raises(ValueError, match="separately"):
        cli.compare(plan, plan, {}, required={}, middle_step=1, voices=(("a", "b"), ("c", "d")))
