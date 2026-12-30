"""The intended phase survives the translation. A measurement is never a pin."""
import pytest
import numpy as np
from superdj import onset_transport as stage
from superdj import onset_route as route


def example(shift, rate=48000, phase=.01375):
    step = round(rate*.150)
    clock = [step*i for i in range(5)]
    rng = np.random.default_rng(rate)
    x = rng.normal(0, .009, (clock[-1], 2)).astype("f")
    phase = round(phase*rate)
    at = clock[2]+phase
    length = round(.019*rate)
    env = np.hanning(length*2)[length:]
    x[at:at+length] += rng.normal(0, .09, (length, 2))*env[:, None]
    y = np.roll(x, shift, axis=0)
    cells = [(t, "unconfirmed", None, 0) for t in clock[:-1]]
    cells[2] = (clock[2], "drums", phase, 0)
    return x, y, cells, clock, clock, rate


@pytest.mark.parametrize("rate", [32000, 44100, 48000, 88200, 96000])
@pytest.mark.parametrize("seconds", [-.004, .001])
def test_restore_observed_attack_with_swing_without_moving_another_cell(rate, seconds):
    shift = round(seconds*rate)
    args = example(shift, rate)
    x, y, cells, starts, targets, _ = args
    before = y.copy()
    after, report = stage.preview(*args, protected=[], contacts=[])
    assert np.array_equal(before, y) and not report["cleared"]
    assert report["candidate_only"] and not report["refused"]
    assert len(report["changed"]) == 1
    row = report["changed"][0]
    assert row["shift"] == shift and row["slot"] == 2 and row["after"] == [0, 0]
    expected = targets[2]+cells[2][2]
    assert row["target"] == expected and row["target"] != targets[2]
    length = round(.010*rate)
    np.testing.assert_array_equal(after[expected-length:expected+length],
                                  x[expected-length:expected+length])
    np.testing.assert_array_equal(y[:row["start"]], after[:row["start"]])
    np.testing.assert_array_equal(y[row["stop"]:], after[row["stop"]:])
    assert len(row["joins"]) == 2 and all(j["quality"]["passed"] for j in row["joins"])
    assert abs(report["db"]) <= .1 and abs(row["db"]) <= 1.


@pytest.mark.parametrize("case", ["frozen", "manual_neighbour", "zero", "late", "early",
                                  "silent", "tempo", "ambiguous", "unconfirmed", "other"])
def test_must_abstain_without_full_proof(case):
    delay = {"zero": 0, "late": 600, "early": -600, "tempo": 11}.get(case, 160)
    args = example(delay)
    x, y, cells, starts, targets, rate = args
    nearby = [targets[2]+650] if case == "manual_neighbour" else []
    if case == "silent":
        x[:] = 0
    if case == "ambiguous":
        y[:, 1] = np.roll(x[:, 1], -delay)
    if case in {"other", "unconfirmed"}:
        cells[2] = (targets[2], case, None if case == "unconfirmed" else 660, 0)
    out, proof = stage.preview(*args, protected=[2] if case == "frozen" else [],
                               contacts=nearby)
    assert not proof["changed"]
    assert proof["db"] == 0.
    np.testing.assert_array_equal(out, y)


def test_late_neighbour_spilling_into_another_cell_remains_unchanged():
    args = example(155)
    x, y, cells, grid, _, rate = args
    cells[3] = (grid[3], "drums", -grid[1]+790, 0)
    out, report = stage.preview(*args, protected=[], contacts=[])
    assert not report["changed"]
    np.testing.assert_array_equal(out, y)


@pytest.mark.parametrize("bad", ["shift", "pin", "contact", "unmatched", "rate", "shared"])
def test_bad_public_controls_are_rejected(bad):
    args = list(example(132))
    if bad == "shift":
        args[2][2] = (args[3][2], "drums", 660, 4)
    if bad == "rate":
        args[-1] = 22050
    if bad == "unmatched":
        args[1] = args[1][:-1]
    if bad == "shared":
        args[1] = args[0]
    with pytest.raises(ValueError):
        stage.preview(*args, protected=[-1] if bad == "pin" else [],
                      contacts=[len(args[1])] if bad == "contact" else [])


def test_after_readback_failure_rolls_back_both_channels(monkeypatch):
    args = example(174)
    take = route.isolated
    calls = []

    def damaged(*data):
        calls.append(True)
        value = take(*data)
        return value if len(calls) == 1 else dict(value, stable_range=[14, 14])

    monkeypatch.setattr(route, "isolated", damaged)
    out, report = stage.preview(*args, protected=[], contacts=[])
    assert len(calls) == 2 and report["refused"] == [[2, "remeasure"]]
    np.testing.assert_array_equal(args[1], out)


def test_whole_deck_headroom_guard_after_local_acceptance(monkeypatch):
    args = example(-156)
    measure = stage._db

    def over(a, b):
        if len(a) == len(args[1]) and not np.array_equal(a, b):
            return .100001
        return measure(a, b)

    monkeypatch.setattr(stage, "_db", over)
    out, report = stage.preview(*args, protected=[], contacts=[])
    assert report["refused"] == [[2, "deck_gain"]]
    assert report["attempted_db"] > .10 and report["db"] == 0.
    np.testing.assert_array_equal(args[1], out)


@pytest.mark.parametrize("event", ["new", "rival", "neighbour"])
def test_new_bright_contact_triggers_local_revert_and_fresh_full_check(monkeypatch, event):
    x, y, cells, starts, targets, rate = example(140)
    step = starts[1]
    src = np.vstack([x, x])
    deck = np.vstack([y, y])
    grid = list(range(0, len(src)+1, step))
    marks = cells + [(t+len(x), *row) for t, *row in cells]
    seen = []

    def competing(source, output, *args):
        seen.append(output.copy())
        values = [dict(offset=None) for _ in grid[1:-1]]
        if not np.array_equal(output[step:3*step], deck[step:3*step]):
            k = 2 if event == "neighbour" else 1
            if event == "rival":
                values[k]["competing_offset"] = 17
            else:
                values[k]["offset"] = 74
        return values

    monkeypatch.setattr(stage, "measure_deck_fronts", competing)
    out, proof = stage.preview(src, deck, marks, grid, grid, rate, protected=[], contacts=[])
    if event == "neighbour":
        assert proof["refused"] == [[2, "changed_neighbour"], [6, "changed_neighbour"]]
        assert not proof["changed"]
        np.testing.assert_array_equal(out, deck)
    else:
        assert len(seen) == 3
        assert [p["slot"] for p in proof["changed"]] == [6]
        assert proof["refused"] == [[2, "new_contact"]]
        assert proof["changed"][0]["after"] == [0, 0]
        np.testing.assert_array_equal(out[:len(x)], deck[:len(x)])
        np.testing.assert_array_equal(seen[-1], out)
        assert not np.array_equal(out, deck)


@pytest.mark.parametrize("rate", [32000, 44100, 48000, 88200, 96000])
def test_spectral_preview_is_additional_and_requires_both_channels(monkeypatch, rate):
    args = example(round(.003*rate), rate)
    source, deck, cells, grid, _, _ = args
    before = source.copy()
    # Isolate a rejected derivative, then actually repeat the independent
    # channel measurements on the dry signal and its proposed translation.
    monkeypatch.setattr(stage.transfer, "_windows", lambda *data: [])
    assert not stage.preview(*args, protected=[], contacts=[])[1]["changed"]
    out, proof = stage.preview(*args, protected=[], contacts=[], check_bands=True)
    entry, = proof["changed"]
    assert entry["spectral_before"]["span"] == [round(.003*rate)]*2
    assert entry["spectral_after"]["span"] == [0, 0]
    for k in ("spectral_before", "spectral_after"):
        assert len(entry[k]["bands"]) >= 3
        assert len(entry[k]["channels"]) == 2
    np.testing.assert_array_equal(source, before)
    assert not np.array_equal(out, deck)
    source[:, 1] = 0.
    deck[:, 1] = 0.
    rolled_back, limits = stage.preview(*args, protected=[], contacts=[], check_bands=True)
    assert not limits["changed"]
    np.testing.assert_array_equal(rolled_back, deck)


@pytest.mark.parametrize("mode", ["left", "right", "ambiguous", "silence"])
def test_split_stereo_rejects_a_rival_lag(mode):
    from superdj.onset_spectrum import stereo_witness
    source, y, cells, grid, _, rate = example(-134)
    target = grid[2]+cells[2][2]
    if mode == "silence":
        y[:] = 0
    elif mode == "ambiguous":
        y += np.roll(y, 160, axis=0)
    else:
        side = int(mode == "left")
        y[:, side] = np.roll(y[:, side], 27)
    assert stereo_witness(source, y, target, target, rate) is None


def test_spectral_candidate_must_pass_again_after_edit(monkeypatch):
    from superdj import onset_spectrum as test
    args = example(140)
    before = test.stereo_witness
    calls = []

    def lost(*data):
        calls.append(True)
        return before(*data) if len(calls) == 1 else None

    monkeypatch.setattr(test, "stereo_witness", lost)
    monkeypatch.setattr(stage.transfer, "_windows", lambda *data: [])
    out, proof = stage.preview(*args, protected=[], contacts=[], check_bands=True)
    assert len(calls) == 2
    assert proof["refused"] == [[2, "remeasure"]]
    np.testing.assert_array_equal(out, args[1])


@pytest.mark.parametrize("peak", [-1., 1.])
def test_full_scale_deck_is_a_refusal_without_modifying_a_single_sample(peak):
    args = example(35)
    x, y, cells, clock, _, _ = args
    cells[1] = (clock[1], "drums", 0, 0)
    y[-1, 0] = peak
    retained = y.copy()
    result, audit = stage.preview(*args, protected=[1], contacts=[])
    assert audit["refused"] == [[1, "protected"], [2, "input_peak"]]
    assert audit["full_scale"] == 1 and audit["counts"] == {"protected": 1, "input_peak": 1}
    assert not audit["cleared"] and not audit["changed"]
    assert np.array_equal(result, retained) and np.array_equal(retained, y)
    assert not np.shares_memory(result, y)
    y[0, 1] = 1.001
    with pytest.raises(ValueError):
        stage.preview(*args, protected=[], contacts=[])
    y[0, 1] = np.nan
    with pytest.raises(ValueError):
        stage.preview(*args, protected=[], contacts=[])
    x[0, 0] = np.nan
    y[0, 1] = 0.
    with pytest.raises(ValueError):
        stage.preview(*args, protected=[], contacts=[])
