"""An isolated forecast has no access to the master, its clocks or truth labels."""
import copy

import numpy as np
import pytest

from tools import album_live as experiment
from superdj import onset_review as checks, onset_dry as dry


def impulses():
    stereo = np.zeros((154000, 2), "f")
    random = np.random.default_rng(864)
    y = [6400*i for i in range(17)]
    x = [v+22050 for v in y]
    lane = dict(x=x, ratio=1, meter=4, extra=None)
    for i, t in enumerate(x[:-1]):
        if i not in (2, 8, 11):
            stereo[t:t+800] = random.normal(0., .03, (800, 2))
    return stereo, lane, y


def test_preflight_has_no_access_to_release_and_keeps_quiet_positions():
    raw, lane, y = impulses()
    start = lane["x"][0]
    deck = raw[start:start+y[-1]].copy()
    old = copy.deepcopy(lane)
    before = raw.copy()
    state, links = experiment.preflight(raw, deck, lane, y, "a", True, lambda a: a.copy())
    assert state["lo"] == 0 and state["hi"] == len(raw)
    assert lane == old
    plan = state["tracks"]["project"]
    events = plan["events"]
    assert len(events) == len(links["project"]) == len(plan["dry"]) == 16
    assert all(events[i][0] is None for i in (2, 8, 11))
    assert sum(e[0] is not None for e in events) >= 10
    forecast = dry.positions(links["project"], plan["dry"], [], 44100)
    saved = experiment.proof_hash(state)
    other = np.zeros_like(deck)
    final = experiment.follow(raw, deck, other, deck.copy(), links)["project"]
    assert experiment.proof_hash(state) == saved
    assert all((d is None) == (r is None) for d, r in zip(plan["dry"], final, strict=True))
    for row, first, last, position in zip(links["project"], plan["dry"], final, forecast, strict=True):
        if first is None:
            continue
        direct = checks.compact(experiment.route.follow(raw, deck, other, deck, row, 44100), 44100)
        assert [first, *last] == direct
        item = checks.describe(row, direct, 44100)
        if item["verdict"] == "within_250us":
            assert position["verdict"] == "within_250us"
    np.testing.assert_array_equal(raw, before)
    with pytest.raises(ValueError):
        experiment.follow(raw, deck, deck, deck, links)


def test_native_layer_rejects_shared_or_inconsistent_arrays():
    raw, lane, y = impulses()
    with pytest.raises(ValueError):
        experiment.detect(raw, raw.view(), lane["x"][:-1], 4)
    with pytest.raises(ValueError):
        experiment.detect(raw, raw[1:].copy(), lane["x"][:-1], 4)
    with pytest.raises(ValueError):
        experiment.preflight(raw, raw[:300], lane, y, "b", False, lambda s: s.copy())
    with pytest.raises(ValueError):
        experiment.stereo_hash(raw.astype(float))
