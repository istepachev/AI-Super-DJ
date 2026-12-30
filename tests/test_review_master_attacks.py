"""Replay a signed interior observation through an actual lossless file."""
import json

import numpy as np
import pytest
import soundfile as sf

from tools.review_deck_transport import pcm_id
from tools.review_master_attacks import read_inputs, review, run, validate


def render(tmp_path, left=249, lag=0):
    rate = 48000
    n = 15000
    center = 7200
    rng = np.random.default_rng(535)
    source = np.zeros((n, 2), dtype="f")
    source[center:center+576] = rng.normal(0., .05, (576, 2))
    other = rng.normal(0, .027, source.shape).astype("f")
    deck = np.roll(source, lag, axis=0)*.8
    mixed = np.pad(deck*.17+other*.95, ((left, left), (0, 0)))
    paths = []
    ids = []
    for key, pcm in zip(("source", "deck", "other", "master"),
                        (source, deck, other, mixed), strict=True):
        target = tmp_path/(key+(".flac" if key == "master" else ".wav"))
        sf.write(target, pcm, rate, subtype="PCM_24" if key == "master" else "FLOAT")
        paths.append(target)
        data, _ = sf.read(target, dtype="float32")
        ids.append(pcm_id(data[left:left+n] if key == "master" else data))
    clock = dict(schema="master-attack-clock-v1", rate=rate, master_start=left, frames=n,
                 source_pcm=ids[0], deck_pcm=ids[1], other_pcm=ids[2], mix_pcm=ids[3],
                 points=[[12, center, center]])
    return paths, clock


@pytest.mark.parametrize("lag", [-19, -12, 0, 12, 35])
def test_actual_flac_signed_result_and_unchanged_transfer(tmp_path, lag):
    paths, clock = render(tmp_path, lag=lag)
    result = review(*read_inputs(paths, clock), clock)
    point, = result["measurements"]
    assert point["isolated"]["range"] == [lag, lag]
    assert point["study"]["stable_range"] == [lag, lag]
    assert point["additional_range"] == [0, 0]
    assert result["requires_review"] == ([12] if abs(lag) > 12 else [])
    assert not result["cleared"] and result["advisory_only"]


def test_reject_wrong_track_and_incomplete_mix(tmp_path):
    paths, clock = render(tmp_path)
    for change in (dict(master_start=False), dict(points=[[1, 0, 1], [1, 2, 3]]),
                   dict(points=[]), dict(frames=1)):
        with pytest.raises(ValueError):
            validate(dict(clock, **change))
    with pytest.raises(ValueError):
        read_inputs(paths, dict(clock, master_start=500))
    with pytest.raises(ValueError):
        read_inputs([paths[0], paths[1], paths[1], paths[3]], clock)
    with pytest.raises(ValueError):
        review(*read_inputs(paths, dict(clock, master_start=0)), clock)
    with pytest.raises(ValueError):
        review(*read_inputs(paths, clock), dict(clock, deck_pcm=clock["source_pcm"]))


def test_review_only_even_with_no_missing_measurement(tmp_path, capsys):
    paths, clock = render(tmp_path)
    path = tmp_path/"clock.json"
    path.write_text(json.dumps(clock), encoding="utf-8")
    fields = ("source", "deck", "other", "master", "clock")
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    options = [token for field, p in zip(fields, paths+[path], strict=True)
               for token in ("--"+field, str(p))]
    assert run(options) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["clock"] == clock
    assert data["measurements"][0]["study"]["estimate"]["status"] == "masked"
    assert before == {p: p.read_bytes() for p in tmp_path.iterdir()}
