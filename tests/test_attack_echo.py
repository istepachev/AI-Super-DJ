"""An audible recurrence is not a new independent drum label."""
from __future__ import annotations

import gzip
import json

import numpy as np
import pytest

from superdj import attack_echo as echoes
from tools import review_fading_repeats as replay


def _setup(rate=48000, gains=(1., .3, .075), *, error=0, offset=0):
    width = round(.125*rate)
    guides = [width*(i+1) for i in range(6)]
    source = np.zeros((8*width, 2), dtype="f4")
    front = np.random.default_rng(855).normal(0, .08, (round(.012*rate), 2))
    hits = []
    for k, gain in enumerate(gains):
        t = guides[2*k]+offset+(error if k == 2 else 0)
        source[t:t+len(front)] += gain*front
        hits.append(t)
    return source, guides, hits


@pytest.mark.parametrize("rate", [16000, 32000, 44100, 48000, 96000, 192000])
def test_three_copies_all_lags_and_shifts_without_retiming(rate):
    x, guides, hits = _setup(rate, offset=-17)
    copy = x.copy()
    rows = [dict(frame=hits[0])]+[dict(frame=None) for _ in guides[1:]]
    origin = 1095
    got = echoes.first_crop(x, guides, rows, rate, origin)
    np.testing.assert_array_equal(x, copy)
    assert got["advisory_only"] and not got["cleared"] and not got["playback_changed"]
    assert got["start"] == origin and got["stop"] == origin+len(x)
    assert len(got["details"]) == 1
    v = got["details"][0]
    assert v["status"] == "fading_repeat" and v["first"] == hits[0]+origin
    assert v["middle"] == [hits[1]+origin]*2 and v["last"] == [hits[2]+origin]*2
    assert v["spacing_error"] == 0
    assert v["projection_db"] == pytest.approx(20*np.log10([.3, .075, .25]), abs=.0001)
    assert rows[-1]["frame"] is None
    assert [len(v) for v in got["checks"][0][1]] == [15]*3


@pytest.mark.parametrize("gains", [(1, 1, 1), (1, .2, .2), (1, .2, .15), (1, 0, .1),
                                    (.1, .3, 1), (1, -.3, .08), (1, .3, 0)])
def test_related_waves_are_not_enough(gains):
    x, g, t = _setup(gains=gains)
    v = echoes.scan(x, g, [[0, t[0]]], 48000)
    assert echoes.score(g, [[0, t[0]]], 48000, v)["counts"].get("fading_repeat", 0) == 0


@pytest.mark.parametrize("rate,delta,expected", [(44100, 11, True), (44100, 12, False),
                                                 (48000, 12, True), (48000, -13, False)])
def test_spacing_uses_the_integer_clock(rate, delta, expected):
    x, g, t = _setup(rate, error=delta)
    a = [[0, t[0]]]
    v = echoes.scan(x, g, a, rate)
    check = echoes.score(g, a, rate, v)["details"]
    assert len(check) == 1
    assert (check[0]["status"] == "fading_repeat") is expected


def _bank():
    x, g, t = _setup()
    a = [[0, t[0]]]
    bank = echoes.scan(x, g, a, 48000)
    return g, a, 48000, json.loads(json.dumps(bank))


@pytest.mark.parametrize("fault", ["slot", "missing", "extra", "level", "infinite", "bad_move",
                                   "wrong_order", "gain", "mask", "same", "uneven", "early"])
def test_changed_or_contradictory_evidence_fails_closed(fault):
    args = _bank()
    key, links = args[3][1]
    row = links[0][0][2]
    if fault == "slot":
        key[0] += 1
    elif fault == "missing":
        del links[1][1]
    elif fault == "extra":
        links.append(links[0])
    elif fault == "level":
        row["levels"][0][0] = float("nan")
    elif fault == "infinite":
        row["rows"][0][3] = float("inf")
    elif fault == "bad_move":
        links[0][1][1] += 1
    elif fault == "wrong_order":
        args[3].reverse()
    elif fault == "mask":
        links[2][-2][2] = links[2][0][2]
    elif fault == "same":
        links[1][3][2] = links[1][0][2]
    elif fault == "gain":
        links[1][-1][2] = None
    elif fault == "uneven":
        for _, _, item in links[1][:10]:
            for take in item["rows"]:
                take[3] -= 5
    else:
        row["rows"][2][0] -= 3
    if fault in {"mask", "same", "gain", "early", "uneven"}:
        assert echoes.score(*args)["counts"].get("fading_repeat", 0) == 0
    else:
        with pytest.raises(ValueError):
            echoes.score(*args)


def test_no_padding_and_no_overlap_or_ineligible_clock():
    x, g, t = _setup()
    with pytest.raises(ValueError):
        echoes.scan(x, g[::-1], [[0, t[0]]], 48000)
    assert echoes.scan(x[:t[0]], g, [[0, t[0]]], 48000)[1][1] == "boundary"
    assert echoes.scan(x, g, [[0, g[0]+3000]], 48000)[1][1] == "ineligible"
    x[t[0]+4] = np.nan
    with pytest.raises(ValueError):
        echoes.scan(x, g, [[0, t[0]]], 48000)


def test_evidence_digest(tmp_path):
    p = tmp_path/"bad.json.gz"
    p.write_bytes(gzip.compress(b"{}"))
    with pytest.raises(ValueError):
        replay.read_bank(p)


def test_eight_recordings_resolve_one_interval_without_creating_a_new_drum():
    data = replay.read_bank()
    r = replay.score(data, detail=True)
    assert r["searched"] == 3953 and r["counts"] == {
        "no_first_repeat": 3929, "no_second_repeat": 5, "boundary": 17, "fading_repeat": 2}
    assert r["endings"] == 1 and r["unresolved"] == [["orig2B", 36]]
    assert not r["cleared"] and r["advisory_only"] and not r["playback_changed"]
    assert len(r["details"]) == 2
    for hit, offset in zip(r["details"], (1262, 1266), strict=True):
        assert hit["source"] == "orig2B" and hit["target"] == 36 and hit["slot"] == 32
        assert hit["step"] == 2 and hit["spacing_error"] == 0
        assert hit["last"] == [hit["guide"]+offset]*2
        assert hit["middle"] == [hit["first"]+16000]*2
        assert hit["last"][0] == hit["first"]+32000
        assert hit["projection_db"] == pytest.approx([-17.57, -28.18, -10.95], abs=.03)
        assert not hit["cleared"]
    data["recordings"][0], data["recordings"][1] = data["recordings"][1], data["recordings"][0]
    with pytest.raises(ValueError):
        replay.score(data)
