"""Source-only and paired evidence must stay distinct at every subdivision."""
from copy import deepcopy

import numpy as np
import pytest

from superdj.attack_refinement import audition, _stereo_proposal
from tools.benchmark_separated_onsets import read_cases, measure, summarize
from tools.benchmark_pulse_choice import read_bank


def burst(rate, meter=3):
    grid = np.rint((np.arange(4*meter)*.12+.18)*rate).astype(int)
    source = np.zeros((int(grid[-1]+.3*rate), 2), dtype=np.float32)
    rows, at = [], []
    for i, guide in enumerate(grid):
        t = int(guide)+round((.008 if i % 2 == 0 else -.006)*rate)
        wave = np.random.default_rng(44+i).standard_normal(round(.012*rate))*.11
        source[t:t+len(wave)] = wave[:, None]*[1, -1]
        rows.append(dict(slot=i, guide=int(guide), reason="original_stereo",
                         frame=t-round(.001*rate)))
        at.append(t)
    layer = source.copy()
    layer[:, 1] *= .83
    return grid, rows, at, source, layer


@pytest.mark.parametrize("rate,meter", [(44100, 3), (48000, 4), (96000, 3)])
def test_each_sixteenth_is_measured_in_the_original_pcm(rate, meter):
    grid, rows, truth, x, y = burst(rate, meter)
    original = deepcopy(rows)
    before = x.copy(), y.copy()
    cells = audition(x, grid, rows, rate, drums=y)
    assert rows == original
    assert np.array_equal(before[0], x) and np.array_equal(before[1], y)
    assert len(cells) == 4*meter
    assert [c["first"] for c in cells] == truth
    assert {c["status"] for c in cells} == {"paired_review"}
    for cell in cells:
        assert cell["first"] != cell["guide"]
        assert cell["original"] == original[cell["slot"]]["frame"]
        assert cell["proposal"]["method"] == "sustained_broadband"
        assert len(cell["drum_check"]["rejected_shifts"]) == 4


@pytest.mark.parametrize("dt", [-.017, .017, -.0005, .0005, None])
def test_time_shifted_or_empty_layer_never_votes(dt):
    grid, rows, truth, x, y = burst(48000)
    layer = np.zeros_like(y) if dt is None else np.roll(y, round(dt*48000), axis=0)
    cells = audition(x, grid, rows, 48000, drums=layer)
    assert [c["first"] for c in cells] == truth
    assert all(c["status"] == "source_only" and "drum_check" not in c for c in cells)


def test_locks_ambiguous_pairs_and_boundaries():
    g, rows, truth, x, y = burst(48000)
    for i, field in enumerate(("manual", "close_pair", "locked", "chirp_fit", "clipped")):
        rows[i]["event"] = {field: True}
    rows[5]["bass_body"] = {"confirmed": True}
    rows[6]["secondary_onsets"] = [{"action": "independent"}]
    original = deepcopy(rows)
    measured = audition(x, g, rows, 48000, drums=y)
    assert rows == original
    assert all(v["status"] == "protected" for v in measured[:7])
    assert measured[4]["first"] is None
    assert all(v["first"] == v["original"] for v in measured[:7])
    bad = deepcopy(rows)
    bad[0]["guide"] += 1
    with pytest.raises(ValueError, match="clocks"):
        audition(x, g, bad, 48000)
    with pytest.raises(ValueError, match="counts"):
        audition(x, g, rows[:-1], 48000)
    with pytest.raises(ValueError, match="aligned"):
        audition(x, g, rows, 48000, drums=y[1:])
    with pytest.raises(ValueError, match="separate"):
        audition(x, g, rows, 48000, drums=x)
    rows[0]["frame"] = int(g[1])
    with pytest.raises(ValueError, match="outside"):
        audition(x, g, rows, 48000)


def test_silence_never_becomes_a_guide_and_duplicates_do_not_confirm():
    g, rows, _, x, y = burst(48000)
    suspect = audition(x, g, rows, 48000, drums=x.copy())
    assert all(c["status"] == "source_only" for c in suspect)
    x[:] = 0.
    empty = [dict(slot=i, guide=int(v), reason="no_verified_rise") for i, v in enumerate(g)]
    no_sound = audition(x, g, empty, 48000, drums=y)
    assert all(c["first"] is None for c in no_sound)


def test_a_marginal_change_must_clear_the_gate_in_both_searches():
    def point(t):
        return dict(reason="difference", frame=t, evidence=dict(contrast=4, innovation=100))
    assert _stereo_proposal(point(114), point(112), 100, 48000) is None
    assert _stereo_proposal(point(114), point(121), 100, 48000) is None
    assert _stereo_proposal(point(114), point(113), 100, 48000)["frame"] == 114
    assert _stereo_proposal(point(114), point(113), 102, 44100) is None


def test_frozen_sources_contain_only_parameters_and_fingerprints():
    old, new = read_cases("archive"), read_cases("holdout")
    assert len(old) == 80 and len(new) == 42
    assert [r["id"] for r in old] == [r["id"] for r in read_bank()]
    assert len(set(s["id"] for s in old+new)) == 122
    assert all(set(s) <= {"id", "config", "sha256", "start", "drums", "mix"} for s in old+new)
    a, b = [{s["sha256"] for s in bank if "sha256" in s} for bank in (old, new)]
    assert len(a) == 53 and len(b) == 30 and not a & b
    assert all(s["config"]["meter"] in (3, 4) for s in old + new)
    assert all(s["config"]["rate"] == 48000 for s in old + new if "sha256" not in s)
    with pytest.raises(ValueError, match="actual drum separation"):
        measure(new[0], {}, None)


def test_frozen_tone_scene_recovers_the_actual_edge_without_music_or_a_gpu():
    old = read_cases("archive")
    idx = next(i for i, v in enumerate(old) if v["id"] == "h38")
    measured = measure(old[idx], {}, None, read_bank()[idx])
    stats = summarize([measured])
    assert stats["source_review"]["preserved"]
    assert stats["source_review"]["gained"] > 0
    assert stats["methods"]["first"]["extras"] == 0
    assert measured["rows"][0]["first"] == measured["rows"][0]["expected"]
    assert measured["rows"][0]["evidence"] == "source_only"
