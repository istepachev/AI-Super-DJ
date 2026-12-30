"""The original template-correlation observations do not imply onset recall."""
import copy
import hashlib

import numpy as np
import pytest
import soundfile as sf

from tools import benchmark_album_history as album


@pytest.fixture(scope="module")
def bank():
    return album.read_bank()


def test_full_programmes_and_unobserved_slots(bank):
    result = album.score(bank)
    assert result["scope"] == {
        "edges": 1024, "at_part_boundary": 22, "selected": 75, "positions": 254400,
        "ternary": 25, "pins": 2941, "any_warning": 776, "any_over": 999,
        "any_over_without_warning": 223,
    }
    for key, values in result["totals"].items():
        n = 127200 if key.endswith("pair") else 254400
        assert [sum(values[k].values()) for k in ("dry", "mix", "forecast")] == [n] * 3
        assert sum(values["late_by_slot"]) == values["forecast"]["late"]
        assert sum(values["over_by_slot"]) == values["mix"]["over_3ms"]
    front = result["totals"]["front_single"]
    assert front["mix"] == dict(absent=154862, within_250us=73314, within_3ms=23525, over_3ms=2699)
    assert front["late_by_slot"] == [272, 513, 310, 439]
    assert front["forecast"]["forecast"] == 1165
    body = result["totals"]["body_single"]
    assert body["forecast"]["late"] == 17484 and body["forecast"]["forecast"] == 34934


def test_preselection_by_source_digest_without_measurements(bank):
    for group in bank["albums"]:
        edges = {v["i"]: v for v in group["edges"]}

        def key(i):
            ids = [edges[i][side]["source"] for side in "ab"]
            return hashlib.sha256("/".join(["transfer-source-01", group["group"], *ids]).encode()).hexdigest()

        chosen = set()
        for part in range(1, len(group["parts"]) + 1):
            items = [i for i in edges if edges[i]["part"] == part]
            for label, small in (("short", True), ("long", False)):
                options = [i for i in items if (len(edges[i]["y"]) <= 49) == small]
                pool = [i for i in options or items if not {i - 1, i, i + 1} & chosen]
                picked = min(pool or set(items) - chosen, key=key)
                assert (label if picked in options else "alternate") in edges[picked]["selection"]
                chosen.add(picked)
        assert len(chosen) == 2 * len(group["parts"])
        for entry in edges.values():
            ternary = any(entry[s]["ratio"] == 1.5 or entry[s]["meter"] == 3 for s in "ab")
            assert ternary == ("ternary" in entry["selection"])
    result = album.score(bank, selected=True, detail=True)
    assert result["scope"]["edges"] == 75
    assert result["scope"]["positions"] == 17280
    assert len(result["late"]) == 156 + 82 + 849 + 694


@pytest.mark.parametrize("signed", [-1, 1])
def test_time_boundaries_use_native_integer_samples(signed):
    assert [album.grade(n * signed) for n in (11, 12, 132, 133)] == [
        "within_250us", "within_3ms", "within_3ms", "over_3ms",
    ]


def test_dual_gate_and_signed_pair():
    assert album.compare(151, None) == "unobserved_warning"
    assert album.compare(-171, 13) == "unsupported_warning"
    assert album.values([100, 659, 0, 1000]) == (None, None)
    assert album.values([100, 660, -170, 539]) == (100, None)
    def row(x, y):
        return {"probes": {"front": [[1, x, 660, y, 540]]}}
    edge = {"y": [0, 5, 6, 7], "a": row(-51, -72), "b": row(54, 65)}
    points = list(album.slots(edge, "front"))
    assert points[5] == (1, "pair", 105, 137)
    assert album.compare(*points[5][2:]) == "late"
    assert points[2] == (0, "pair", None, None)
    assert points[8] == (2, "pair", None, None)


@pytest.mark.parametrize("where", ["meter", "extra", "duplicate_slot", "order", "bounds", "hash", "clock"])
def test_corrupt_rows_rejected(bank, where):
    first = copy.deepcopy(bank["albums"][0]["edges"][0])
    data = {**bank, "albums": [{**bank["albums"][0], "edges": [first]}, *bank["albums"][1:]]}
    if where == "meter":
        first["a"]["meter"] = 0
    elif where == "extra":
        first["b"]["ratio"] = 1.5
        first["b"]["extra"] = None
    elif where == "duplicate_slot":
        first["a"]["probes"]["front"] = [[2, 0, 980, 0, 900]] * 2
    elif where == "order":
        first["i"] = 2
    elif where == "bounds":
        first["begin"] = first["end"]
    elif where == "hash":
        first["pcm"] = "broken"
    else:
        first["y"][1] = 0
    with pytest.raises(ValueError):
        next(album.members(data))


def test_lossless_decode_checks_the_overlap_and_entire_part(tmp_path, monkeypatch):
    x = (np.arange(512, dtype="<i4") << 12).reshape(256, 2)
    src = tmp_path / "audio.flac"
    sf.write(src, x, 44100, subtype="PCM_24")
    part = hashlib.sha256(x).hexdigest()
    edge = dict(part=1, begin=10, end=194, pcm=hashlib.sha256(x[10:194]).hexdigest())
    data = {"albums": [{"parts": [[256, part]], "edges": [edge]}]}
    monkeypatch.setattr(album, "members", lambda _: iter(()))
    assert album.check_masters(data, {part: src}) == 1
    for where, match in [(193, "overlap"), (194, "part checksum")]:
        y = x.copy()
        y[where] += 256
        sf.write(src, y, 44100, subtype="PCM_24")
        with pytest.raises(ValueError, match=match):
            album.check_masters(data, {part: src})
