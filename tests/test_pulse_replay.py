"""A replay must use the exact archived clock without looking up answers."""
import copy
import gzip
import json

import numpy as np
import pytest

from tools import replay_pulse_archive as replay


def case():
    guides = list(range(0, 12000, 1000))
    data = replay.measurement("b"*64, 3, "head", guides, [None]*12)
    item = dict(window="w0001", source_sha256="b"*64, guides=guides, meter=3,
                role="head", lo=0, stop=13000, separate_clip=True, source_pcm="c"*64,
                drums_pcm="d"*64, binding=data["binding"])
    rows = [dict(guide=t, slot=i) for i, t in enumerate(guides)]
    rows[1].update(frame=1009, event={"offset": 9})
    rows[2].update(frame=1998, event={"offset": -2}, clipped=True)
    rows[3].update(secondary_onsets=[dict(slot=3, action="additional", frame=2920)])
    return item, rows


def test_manifest_checks_meter_subdivisions_and_uniqueness():
    item, _ = case()
    bank = [dict(window=item["window"], binding=item["binding"])]
    assert replay.validate_manifest([item], bank) == [item]
    for patch in ({"meter": 4}, {"role": "tail"}, {"lo": 1}, {"stop": 10999},
                  {"guides": [g+1 for g in item["guides"]]}, {"binding": "0"*64},
                  {"drums_pcm": None}, {"separate_clip": 1}):
        with pytest.raises(ValueError):
            replay.validate_manifest([dict(item, **patch)], bank)
    with pytest.raises(ValueError):
        replay.validate_manifest([item, item], bank+[dict(window="w0002", binding="0"*64)])


def test_extract_does_not_count_clipped_or_additional_attacks():
    item, rows = case()
    result = replay.extract(item, rows, 13000)
    assert result["offsets"] == [None, 9]+[None]*10
    for i, patch in [(0, {"slot": 1}), (1, {"guide": 999}), (1, {"frame": 1010}),
                     (4, {"event": {"offset": -3000}, "frame": 1000})]:
        broken = copy.deepcopy(rows)
        broken[i].update(patch)
        with pytest.raises(ValueError):
            replay.extract(item, broken, 13000)
    with pytest.raises(ValueError):
        replay.extract(item, rows[1:], 13000)


def test_checkpoint_bound_to_pipeline_and_results(tmp_path, monkeypatch):
    item, rows = case()
    monkeypatch.setattr(replay, "validate_storage_path", lambda path: None)
    path, key = replay._job(item, "one", tmp_path.resolve())
    data = dict(id=key, window="w0001", rows=rows, result=replay.extract(item, rows, 13000), length=13000)
    replay._save(path, data)
    assert replay._load(item, path, key) == data
    with pytest.raises(FileExistsError):
        replay._save(path, data)
    with pytest.raises(ValueError):
        replay._load(item, *replay._job(item, "two", tmp_path.resolve()))
    data["result"]["offsets"][1] = -9
    path.write_bytes(gzip.compress(json.dumps(data).encode()))
    with pytest.raises(ValueError):
        replay._load(item, path, key)


def test_four_control_shifts_use_the_original_signal(monkeypatch):
    x = np.arange(20000)
    calls = []
    def test(dry, wet, pos, rate):
        calls.append(int(wet[pos]-dry[pos]))
        return calls[-1] in (0, 24)
    monkeypatch.setattr(replay, "_guard", test)
    monkeypatch.setattr(replay, "local_delay", lambda *args: {"lag": 0})
    result = replay.shift_checks(x, x, [{"event": {"proof": {"frame": 9000, "action": "new"}}},
                                        {"secondary_onsets": [{"frame": 30, "action": "additional"}]}])
    assert calls == [0, -816, 816, -24, 24]
    assert len(result["tested"]) == len(result["alarms"]) == len(result["unscored"]) == 1
    assert result["alarms"][0][-1] == 24 and result["unscored"][0][-1] == "edge"
