"""An existing envelope, a second onset and a drum vote are separate evidence."""
from copy import deepcopy
import json

import numpy as np
import pytest

from superdj.attack_witness import _noise_front, compare_layers, inspect_layers
from tools.pulse_test_signals import tones


def scene(rate=44100, meter=3, mode=2):
    x, y, g, labels = tones(seed=7633, meter=meter, mode=mode, rate=rate, step=.125)
    return x, y, g[:20], [d[2] for d in labels]


def points(grid):
    return [dict(slot=i, guide=int(t), event=None, reason="no_verified_rise")
            for i, t in enumerate(grid)]


@pytest.mark.parametrize("rate,meter", [(32000, 3), (44100, 3), (48000, 4), (88200, 4), (96000, 4)])
@pytest.mark.parametrize("mode", [0, 1, 2])
def test_broadband_measurement_finds_actual_rise_independently_of_the_seed(rate, meter, mode):
    x, y, g, labels = scene(rate, meter, mode)
    for i in [0, 5, 15]:
        t = labels[i]
        for late in [0, round(.00031*rate)]:
            p = _noise_front(x, y, t+late, rate)
            assert p and abs(p["frame"]-t)*4000 <= rate
            assert len(p["trials"]) == 6 and p["frame"] in p["trials"]
    for i in [1, 2, 3, 7]:
        assert _noise_front(x, y, int(labels[i] or g[i]), rate) is None


@pytest.fixture(scope="module")
def witnesses():
    x, y, g, labels = scene()
    original = x.copy(), y.copy()
    selected = [0, 1, 2, 5, 7, 10, 15]
    reports = []
    for start in [0, 233, 530, 1521, 2357]:
        clock = g-start
        rows = points(clock)
        rows[5].update(frame=labels[5]+345-start, reason="multiband",
                       event=dict(method="multiband", offset=labels[5]+345-int(g[5])))
        rows[2].update(locked=True)
        old = deepcopy(rows)
        report = inspect_layers(x[start:], y[start:], clock, rows, 44100,
                                origin=start, examine=selected)
        assert old == rows and report["protected"] == [2]
        assert all(v["slot"] not in (1, 2, 7, 10) for v in report["cells"]
                   if v["status"] == "measured")
        reports.append(report)
    assert np.array_equal(x, original[0]) and np.array_equal(y, original[1])
    votes = points(g)
    votes[5]["frame"] = labels[5]+345
    return json.loads(json.dumps(reports, allow_nan=False)), votes, labels


def test_separate_instrument_does_not_replace_primary_or_claim_an_extra_vote(witnesses):
    reports, votes, labels = witnesses
    saved = deepcopy(votes)
    data = compare_layers(reports, votes, 44100)
    assert votes == saved and data["advisory_only"]
    entries = {(v["slot"], v["method"]): v for v in data["measurements"]}
    for i, late, actual in [(5, 16, 1), (15, 15, 2)]:
        row = entries[i, "bright_attack"]
        assert row["frame"]-labels[i] == late
        assert row["noise_onset"]-labels[i] == actual
        assert row["votes"] == row["noise_votes"] == list(range(5))
        assert row["status"] == ("separate_time" if i == 5 else "unassigned")
    assert entries[5, "bright_attack"]["primary"] == labels[5]+345
    assert all(v["frame"] is None for v in
               compare_layers(reports[:4], votes, 44100)["measurements"])


@pytest.mark.parametrize("field", ["duplicate", "phase", "layer", "noise", "origin",
                                   "missing", "changed_trial", "excess_shift"])
def test_subset_or_changed_proof_cannot_revalidate_the_contact(witnesses, field):
    reports, votes, _ = witnesses
    cropped = deepcopy(reports)
    cell = next(v for v in cropped[0]["cells"] if "noise_onset" in v)
    if field == "duplicate":
        cropped[0]["cells"].append(cell)
    elif field == "phase":
        cell["views"][1]["shift"] = 0
    elif field == "layer":
        next(iter(cell["layer"].values()))["rejected_shifts"].pop()
    elif field == "noise":
        cell["noise_onset"]["trials"][0] += 5
    elif field == "origin":
        cropped[1]["start"] = 0
    elif field == "missing":
        cell["noise_onset"]["measurements"][0]["views"].pop()
    elif field == "changed_trial":
        cell["views"][1]["trials"][0] += 5
    elif field == "excess_shift":
        cell["noise_onset"]["layer"]["broadband_delay"]["lag"] = 8
    with pytest.raises(ValueError):
        compare_layers(cropped, votes, 44100)


def test_refuse_an_absent_or_displaced_layer_or_wrong_clock():
    x, y, g, labels = scene()
    rows = points(g)
    for layer in (x, x.copy(), y[1:]):
        with pytest.raises(ValueError):
            inspect_layers(x, layer, g, rows, 44100)
    for delta in [22, -22, 750, -750]:
        wrong = np.roll(y, delta, axis=0)
        data = inspect_layers(x, wrong, g, rows, 44100, examine=[5])
        assert all(v["status"] != "measured" for v in data["cells"])
    rows[1]["guide"] += 1
    with pytest.raises(ValueError):
        inspect_layers(x, y, g, rows, 44100)
