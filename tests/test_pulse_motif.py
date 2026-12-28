import json

import numpy as np
import pytest

from superdj.pulse_motif import repeated_changes


def fixture(meter=4, rate=48000, division=0, side=False, shifts=None):
    rng = np.random.default_rng(8149)
    ticks = np.rint(rate * (.24 + np.arange(6 * meter * 4) * .09833)).astype(int)
    audio = np.zeros((ticks[-1] + round(.18 * rate), 2), dtype="float32")
    stamp = rng.uniform(-.32, .32, round(.026 * rate))
    stamp[0] = .25
    slots = np.arange(division, len(ticks), 4 * meter)
    positions = {}
    if shifts is None:
        shifts = [-7., .27, 8.3, 5., -22., 14.6]
    for j, (i, offset) in enumerate(zip(slots, shifts)):
        at = int(ticks[i] + round(rate * offset * .001))
        positions[int(i)] = at
        audio[at:at+len(stamp)] += (.4+.08*j) * stamp[:, None] * [1, -1 if side else 1]
    return audio, ticks, positions


@pytest.mark.parametrize("rate,meter", [(16000, 3), (44100, 4), (48000, 3), (96000, 4)])
@pytest.mark.parametrize("division", range(4))
def test_exact_recurrence_on_every_subdivision(rate, meter, division):
    side = bool(division % 2)
    src, ticks, true = fixture(meter, rate, division, side)
    before = src.copy()
    result = repeated_changes(src, ticks, rate, beats_per_bar=meter,
                              examine=true, origin=531)
    rows = json.loads(json.dumps(result, allow_nan=False))["cells"]
    assert len(rows) == len(true) and result["advisory_only"]
    for row in rows:
        k = row["slot"]
        assert row["status"] == "repeated_change"
        assert row["guide"] == ticks[k] + 531
        assert row["frame"] == true[k] + 531
        assert row["corroborating_frames"] == [true[k]+531] * 2
        event, = row["evidence"]
        assert event["component"] == ("side" if side else "mid")
        assert event["subdivision"] == division
        assert event["beat"] == 1
        assert len(event["peers"]) == 5
        assert all(p["slot"] // (4*meter) != k // (4*meter) for p in event["peers"])
    np.testing.assert_array_equal(src, before)


def test_displaced_sound_not_clock_and_muted_subject():
    src, ticks, truth = fixture()
    k = 16
    for ds in (24, -24, 816, -816, None):
        at = ticks[k]
        other = src.copy()
        idx = at + np.arange(-3800, 3800)
        other[idx] = src[idx-ds] if ds is not None else 0
        test = repeated_changes(other, ticks, 48000, beats_per_bar=4, examine=[k])
        if ds is None:
            assert not test["cells"]
        else:
            assert test["cells"][0]["frame"] == truth[k]+ds


def test_abundant_same_bar_is_not_independent_or_a_second_peer():
    src, ticks, truth = fixture()
    src[ticks[48]-4000:] = 0
    for i in [4, 8, 12, 20, 24, 28, 36, 40, 44]:
        src[ticks[i]-4000:ticks[i]+4000] = src[ticks[0]-4000:ticks[0]+4000]
    assert not repeated_changes(src, ticks, 48000, beats_per_bar=4)["cells"]


def test_competing_changes_stay_separate():
    a, ticks, base = fixture()
    b, _, _ = fixture(side=True, shifts=[-12]*6)
    result = repeated_changes(a+b, ticks, 48000, beats_per_bar=4, examine=[32])
    row, = result["cells"]
    assert len(row["evidence"]) == len(row["fronts"]) == 2
    assert row["status"] == "competing_changes"
    assert row["frame"] is None and row["corroborating_frames"] is None


def test_pure_tone_and_unrelated_bursts():
    src, ticks, subjects = fixture()
    sine = .32*np.sin(np.arange(len(src)) * 2*np.pi*90./48000)
    rng = np.random.default_rng(184)
    for k in subjects:
        i = subjects[k]
        src[i:i+1248] = rng.normal(0., .1, (1248, 2))
    for example in (src, np.stack((sine, sine), axis=1), src * 0):
        assert not repeated_changes(example, ticks, 48000, beats_per_bar=4)["cells"]


@pytest.mark.parametrize("extra", [
    {"beats_per_bar": 5}, {"beats_per_bar": True}, {"origin": -1},
    {"origin": 1.5}, {"examine": [-1]}, {"examine": [True]}, {"examine": [96]},
    {"examine": 4}, {"examine": [1.5]}])
def test_bad_arguments(extra):
    src, ticks, _ = fixture()
    with pytest.raises(ValueError):
        repeated_changes(src, ticks, 48000, **dict({"beats_per_bar": 4}, **extra))

@pytest.mark.parametrize("rate,meter,width", [(48000, 3, 4363), (44100, 4, 5700),
                                               (48000, 4, 8000)])
def test_timing_at_outer_part_of_subdivision(rate, meter, width):
    clocks = np.arange(6*meter*4) * width + 2*width
    x = np.zeros((int(clocks[-1])+2*width, 2))
    start = clocks[::4*meter] - round(.42*width) if meter == 3 else clocks[::4*meter]+round(.36*width)
    for i in start:
        x[i:i+480] = np.random.default_rng(31).normal(0, .08, (480,1))
        x[i] = .25
    probe = repeated_changes(x, clocks, rate, beats_per_bar=meter, examine=[0])
    assert probe["cells"][0]["frame"] == start[0]


def test_two_sharp_edges_keep_their_own_times():
    x, ticks, truth = fixture(shifts=[0]*6)
    x[:] = 0
    pulse = np.random.default_rng(48).normal(0., .1, (380, 1))
    pulse[0] = .4
    for t in truth.values():
        x[t:t+380] = pulse
        x[t+1040:t+1420] = .6 * pulse
    for ds in (0, 816, -816):
        src = x.copy()
        idx = ticks[0] + np.arange(-4100, 4100)
        src[idx] = x[idx-ds]
        row, = repeated_changes(src, ticks, 48000, beats_per_bar=4, examine=[0])["cells"]
        assert row["frame"] is None
        assert [p["frame"]-int(ticks[0]) for p in row["fronts"]] == [ds, ds+1040]


def test_chain_of_close_measurements_cannot_merge():
    from superdj.pulse_motif import _fronts
    rows = [dict(peers=[1, 2, 3], gain_db=16, frame=t, corroborating_frames=[t-1,t+1])
            for t in [10, 20, 30]]
    clusters = _fronts(rows, 48000)
    assert [r["evidence_indices"] for r in clusters] == [[0, 1], [2]]
    assert clusters[0]["corroborating_frames"] == [9, 21]


def test_peer_disagreement_cannot_cast_a_vote(monkeypatch):
    from superdj import pulse_motif as pm
    src, g, stamps = fixture()
    vote = pm._votes

    def inject(*args):
        for slot, times, triple in vote(*args):
            if slot in (16, 32, 48):
                # The winning peak is 250 us away. The extended interval
                # is incompatible even though that peak alone is in range.
                triple[:, 0] = 12
                times = [times[1]-1, times[1], times[1]]
            yield slot, times, triple

    monkeypatch.setattr(pm, "_votes", inject)
    assert not pm.repeated_changes(src, g, 48000, beats_per_bar=4, examine=[0])["cells"]


@pytest.mark.parametrize("rate,meter", [(44100, 3), (48000, 4)])
@pytest.mark.parametrize("direction", [-1, 1])
def test_border_is_separate_and_tracks_absolute_audio(rate, meter, direction):
    src, ticks, truth = fixture(meter, rate, division=2, side=True,
                                shifts=[1, 0, direction * 52.3, 0, -3, 6])
    k = list(truth)[2]
    base = repeated_changes(src, ticks, rate, beats_per_bar=meter, origin=413)
    out = repeated_changes(src, ticks, rate, beats_per_bar=meter, origin=413,
                           inspect_borders=True)
    borders = out.pop("borders")
    assert out == base
    assert k not in {row["slot"] for row in base["cells"]}
    edge, = [event for event in borders if event["template_slot"] == k]
    assert edge["nearest_slot"] == k + direction
    assert edge["frame"] == truth[k] + 413
    assert edge["status"] == "border_review" and edge["advisory_only"]
    assert edge["bracket_slots"] == sorted((k, k+direction))
    assert json.dumps(edge, allow_nan=False)
    src[truth[k]:truth[k]+round(.026*rate)] = 0
    assert not repeated_changes(src, ticks, rate, beats_per_bar=meter,
                                inspect_borders=True, examine=[k])["borders"]


def test_border_requires_ordinary_peers_and_never_uses_its_own_bar():
    src, ticks, truth = fixture(division=3, shifts=[51] * 6)
    out = repeated_changes(src, ticks, 48000, beats_per_bar=4, inspect_borders=True)
    assert not out["borders"]
    with pytest.raises(ValueError):
        repeated_changes(src, ticks, 48000, beats_per_bar=4, inspect_borders="true")


def test_support_on_boundary_cannot_select_either_grid_position():
    from superdj.pulse_motif import _border_report

    entry = dict(frame=2004, corroborating_frames=[1996, 2004], gain_db=11., peers=[])
    event, = _border_report({0: [entry]}, np.array([960, 2960]), 48000, 40)
    assert event["nearest_slot"] is None
    assert event["frame"] == 2004
