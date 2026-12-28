import json

import numpy as np
import pytest
import soundfile as sf

from superdj.history import content_hash
from superdj.pulse_bar_clock import propose_bar_clock, context_bar_clock
from tools.review_source_pulses import review, _native


def guides(n, period=.69):
    return .18+np.arange(n+1)*period


def test_missing_two_beats_displace_far_boundary_not_cue():
    beats = guides(52)
    bars = beats[[0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 42, 46, 50]]
    q = np.rint(np.linspace(beats[0], beats[46], 49)*48000).astype(int)
    orig = q.copy()
    out = propose_bar_clock(beats, bars, q, 48000, role="head", beats_per_bar=4)
    assert np.array_equal(orig, q)
    assert out["quarter_frames"] == np.rint(beats[:49]*48000).tolist()
    assert out["interior_terminal"]
    assert out["terminal_delta_frames"] == round(1.38*48000)
    assert out["supported_interiors"] == out["interior_count"] == 35
    assert out["previous_supported_interiors"] < 8
    assert sum(out["strides"]) == 50
    assert not {"observed", "drums", "event"} & set(out)
    for data in [np.delete(beats, 48), np.sort(np.r_[beats, beats[48]+.01])]:
        with pytest.raises(ValueError, match="terminal beat"):
            propose_bar_clock(data, bars, q, 48000, role="head", beats_per_bar=4)


@pytest.mark.parametrize("m", [3,4])
@pytest.mark.parametrize("role", ["head", "tail"])
def test_rubato_omitted_bar_and_doubled_markers_keep_meter(m, role):
    bars = 1.0 + np.r_[0., np.cumsum(np.linspace(.49,.53,12)*m)]
    beats = np.interp(np.arange(12*m+1)/m, np.arange(13), bars)
    labels = np.sort(np.r_[beats, (beats[:-1]+beats[1:])/2])
    q = np.rint(np.linspace(*bars[[0,-1]], len(beats))*44100).astype(int)
    result = propose_bar_clock(labels, np.delete(bars, 7), q, 44100,
                               role=role, beats_per_bar=m)
    clock = np.asarray(result["quarter_frames"])
    assert result["strides"][6] == 2*m
    assert np.array_equal(clock[[0,-1]], q[[0,-1]])
    assert result["previous_supported_interiors"] < result["supported_interiors"]
    assert len(clock) == len(q)
    assert result["maximum_guide_move_frames"] > 1800
    assert result["terminal_delta_frames"] == 0
    assert all(a == b for a,b in result["by_third"])


def test_reject_poor_first_third_or_misleading_anchor():
    ticks = guides(48)
    q = np.rint(ticks*48000).astype(int)
    for beats, bars in [(ticks[15:], ticks[::4]), (ticks,ticks[4::4]),
                        (ticks, ticks[[0,3,8,12,16,20,24,28,32,36,40,44,48]]),
                        (ticks,ticks[:-1:4]), (ticks,ticks[::4]+.05)]:
        with pytest.raises(ValueError):
            propose_bar_clock(beats,bars,q,48000,role="head",beats_per_bar=4)
    for m, role, rate, frames in [(5,"tail",48000,q), (3,"head",44100,q[:4]),
                                  (4,"both",48000,q), (4,"tail",8,q),
                                  (4,"head",48000,q.astype(float))]:
        with pytest.raises(ValueError):
            propose_bar_clock(ticks,ticks[::4],frames,rate,role=role,beats_per_bar=m)


@pytest.mark.parametrize("recorded", [False, True])
def test_optional_audio_review_of_new_window_has_own_counts(tmp_path, monkeypatch, recorded):
    from superdj import pulse_reclock
    from superdj.pulse_clock import subdivision_guides
    # Keep a recognisable original-search result even when a second clock
    # is also reviewed. The input paths must never become this result.
    monkeypatch.setattr(pulse_reclock, "compare_search",
                        lambda x, y, q, *args, **kw: dict(last=int(q[-1])))
    rate = 16000
    times = guides(36, .6)
    labels = times[[0,4,8,12,16,20,24,26,30,34]]
    grid = np.rint(np.linspace(times[0],times[30],33)*rate).astype(int).tolist()
    x = np.zeros((round(23*rate),2), dtype="float32")
    # This attack is beyond the terminal boundary of the initial
    # clock. A metadata-only extension must not claim that it heard it.
    hit = round(times[31]*rate)
    x[hit:hit+450] = np.random.default_rng(32).normal(0., .16, (450,2))
    src, layer = tmp_path/"a.wav", tmp_path/"b.wav"
    for path, gain in [(src,1.),(layer,.8)]:
        sf.write(path, x*gain, rate, subtype="FLOAT")
    request = dict(source=src, drums=layer, source_sha256=content_hash(src),
                   drums_sha256=content_hash(layer), quarter_frames=grid,
                   role="head", beats_per_bar=4, rate=rate, compare_bar_clock=True,
                   model=dict(beats=times, downbeats=labels))
    if recorded:
        ticks = subdivision_guides(grid)
        ticks[1] += 1
        request["subdivision_frames"] = ticks.tolist()
    doc = json.loads(json.dumps(review(request), default=_native, allow_nan=False))
    fresh = doc["bar_comparison"]["review"]
    assert doc["quarter_frames"] == grid
    assert doc["metrics"]["observed_per_subdivision"] == [0]*4
    assert doc["alternative"]["last"] + doc["alternative"]["window_start_frame"] == grid[-1]
    assert "subdivision_frames" not in fresh
    if recorded:
        assert doc["subdivision_frames"] == request["subdivision_frames"] == ticks.tolist()
    assert fresh["bar_comparison"] is None
    assert fresh["metrics"]["observed_per_subdivision"] == [1,0,0,0]
    assert fresh["points"][124]["frame"] == hit
    assert fresh["contexts"][0]["stop"] > doc["contexts"][0]["stop"]
    with pytest.raises(ValueError):
        review(dict(request, compare_bar_clock=1))
    with pytest.raises(ValueError):
        review(dict(request, model={}))


@pytest.mark.parametrize("role", ["head","tail"])
@pytest.mark.parametrize("m", [3,4])
def test_short_clock_keeps_real_terminal_and_counts_only_its_interior(m,role):
    grid = guides(10*m, .55)
    start = 5*m
    q = np.rint(grid[start:start+m+1]*48000).astype(int)
    opts = dict(rate=48000, role=role, beats_per_bar=m)
    result = context_bar_clock(grid,grid[::m],q,**opts)
    assert result["context_quarters"] == 4*m
    assert result["supported_interiors"] == m-1
    assert result["quarter_frames"] == q.tolist()
    assert result["anchor_delta_frames"] == result["terminal_delta_frames"] == 0
    # There are no independent beat labels in the selected bar.
    with pytest.raises(ValueError):
        context_bar_clock(np.delete(grid,np.arange(start+1,start+m)),grid[::m],q,**opts)
    # No downstream labels to verify the additional bars.
    with pytest.raises(ValueError):
        section = grid[start:start+2*m+1]
        context_bar_clock(section,section[::m],q,**opts)


def test_only_diagnostic_mode_can_move_a_missing_anchor():
    times = guides(36, .55)
    q = np.rint(times[-17:]*48000).astype(int)
    opts = dict(rate=48000, role="tail", beats_per_bar=4)
    with pytest.raises(ValueError,match="anchor"):
        context_bar_clock(times[:-4],times[:-4:4],q,**opts)
    result = context_bar_clock(times[:-4],times[:-4:4],q,allow_nearby=True,**opts)
    assert result["quarter_frames"] == np.rint(times[-21:-4]*48000).tolist()
    assert result["anchor_delta_frames"] == -round(2.2*48000)
    assert len(result["quarter_frames"]) == 17
    with pytest.raises(ValueError):
        context_bar_clock(times[:-16],times[:-16:4],q,allow_nearby=True,**opts)


def test_measurement_advisory_compares_absolute_source_clock_and_preserves_evidence():
    from superdj.pulse_map import _profile_geometry
    beats = guides(52)
    actual = beats[[0,4,8,12,16,20,24,28,32,36,40,42,46,50]]
    record = dict(beats=beats.tolist(), downbeats=actual.tolist())
    q = np.rint(np.linspace(beats[0], beats[46], 49)*48000).astype(int)
    cells = [[i*8000, None, "unverified", False, None] for i in range(192)]
    cells[13][1:4] = [104000, "verified_ramp", True]
    cells[14][1:4] = [107600, "verified_ramp", True]
    cells[15][1:4] = [107620, "no_verified_rise", False]
    data = dict(cells=cells, target_frames=[i*8000 for i in range(len(cells))])
    initial = json.dumps(data)
    _profile_geometry(data, q, 48000, 4, "head", record)
    assert data["bar_support"]["status"] == "remeasure"
    assert data["bar_support"]["proposed_source_frames"][0] == q[0]
    assert data["bar_support"]["proposed_source_frames"][-1] == round(beats[48]*48000)
    assert data["review_spacing"]["measured"] == 2
    conflict, = data["review_spacing"]["conflicts"]
    assert conflict["left_slot"] == 13 and conflict["right_slot"] == 14
    assert conflict["reason"] == "extension"
    assert not data["bar_support"]["audio_checked"]
    assert data["bar_support"]["advisory_only"]
    assert data["review_spacing"]["advisory_only"]
    for key, value in json.loads(initial).items():
        assert data[key] == value
    _profile_geometry(data, q, 48000, 4, "head", dict(beats=[], downbeats=[]))
    assert data["bar_support"]["status"] == "unavailable"
