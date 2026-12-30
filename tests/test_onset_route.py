"""Signed checks across all subdivisions of a rendered transition."""
from fractions import Fraction

import numpy as np
import pytest

from superdj import onset_route as route


def _clock():
    return ([(100, "drums", -3, 0), (200, "bass", 4, 0), (300, "other", -12, -12),
             (400, "unconfirmed", None, 0)],
            [100, 200, 288, 400, 500], [0, 100, 199, 300, 400])


def test_raw_event_mapped_through_a_moved_control_and_an_earlier_opening():
    rows = route.clock(*_clock())
    assert rows[0]["status"] == "outside_clip" and rows[0]["target"] is None
    assert rows[1]["phase"] == [9, 2] and rows[1]["target"] == 104
    assert rows[2]["phase"] == [0, 1] and rows[2]["source"] == 288
    assert rows[3]["status"] == "unconfirmed" and rows[3]["source"] is None
    assert route.residual(rows[1], [-1, 0]) == (Fraction(-3, 2), Fraction(-1, 2))
    assert route.residual(rows[2], [0, 0]) == (0, 0)
    assert route.classify(rows[0], {}, 44100) == "outside_clip"
    assert route.classify(rows[3], {}, 44100) == "unconfirmed"


@pytest.mark.parametrize("change", ["tick", "fraction", "order", "terminal", "wrong_role",
                                     "boolean", "extra", "meter", "absent"])
def test_mapping_rejects_bad_evidence(change):
    rows, x, y = _clock()
    if change == "tick":
        x[2] += 12
    elif change == "fraction":
        x[2] = 288.
    elif change == "order":
        y[1] = 202
    elif change == "terminal":
        x.pop()
    elif change == "wrong_role":
        rows[0] = (100, "unknown", -3, 0)
    elif change == "boolean":
        rows[0] = (100, "drums", False, 0)
    elif change == "extra":
        rows[3] = (400, "unconfirmed", 0, 0)
    elif change == "meter":
        rows.pop()
        x.pop()
        y.pop()
    elif change == "absent":
        rows[0] = (100, "drums", None, 0)
    with pytest.raises(ValueError):
        route.clock(rows, x, y)


@pytest.mark.parametrize("a, b, c, expected", [
    (11, 11, 11, "within_250us"), (-11, -11, 0, "within_3ms"),
    (12, 12, 0, "within_3ms"), (133, 133, 0, "over_3ms"),
    (-132, -132, 0, "over_3ms"), (0, 12, 0, "source_disagreement"),
    (0, 0, -12, "transfer_disagreement"), (None, 0, 0, "no_isolated_match"),
    (0, None, 0, "no_master_match"), (0, 0, None, "no_transfer_match")
])
def test_never_round_off_a_half_sample_before_grading(a, b, c, expected):
    row = route.clock(*_clock())[1]
    evidence = {k: [n, n] if n is not None else None
                for k, n in zip(("isolated", "master", "transfer"), (a, b, c))}
    assert route.classify(row, evidence, 44100) == expected


def _scene(shift, rate):
    random = np.random.default_rng(42)
    at = round(.18*rate)
    center = round(.20*rate)
    source = random.normal(0, .04, (2*center, 2))
    other = random.normal(0, .05, source.shape)
    deck = np.roll(source, center-at+shift, axis=0)
    row = dict(status="measured", source=at, target=center, phase=[0, 1], grid=center)
    return source, deck, other, row


@pytest.mark.parametrize("shift,rate", [(-33, 32000), (0, 44100), (84, 48000)])
def test_rescan_three_signals_and_both_physical_clocks(shift, rate):
    x, y, z, row = _scene(shift, rate)
    proof = route.follow(x, y, z, .66*y+.4*z, row, rate)
    for name in ("isolated", "master", "transfer"):
        move = 0 if name == "transfer" else shift
        group = proof[name]
        assert group["stable_range"] == [move, move]
        assert len(group["observations"]) == 5
        assert all(w["signed"] == [move, move] for w in group["observations"])
        if name != "isolated":
            assert len(group["negatives"]) == 4
            assert all(value is None for _, value in group["negatives"])


def test_an_absent_deck_cannot_be_confirmed_via_another_comparison():
    x, y, z, row = _scene(0, 48000)
    proof = route.follow(x, y, z, z.copy(), row, 48000)
    assert proof["isolated"]["stable_range"] == [0, 0]
    assert proof["master"]["stable_range"] is None
    assert proof["transfer"]["stable_range"] is None
    assert route.classify(row, {k: w["stable_range"] for k, w in proof.items()},
                          48000) == "no_master_match"


def test_repetition_at_an_edge_is_required_and_invalid_clocks_are_rejected():
    x, y, z, row = _scene(0, 48000)
    at = round(.1*48000)
    a = route.isolated(x, x, at, at, 48000)
    assert a["observations"][0]["signed"] == [0, 0]
    assert a["observations"][1]["signed"] is None
    assert a["stable_range"] is None
    with pytest.raises(ValueError):
        route.isolated(x, x, at, at, 24000)
    with pytest.raises(ValueError):
        route.isolated(x, x, at, len(x), 48000)
    with pytest.raises(ValueError):
        route.follow(x, y, z[:-1], z, row, 48000)
    with pytest.raises(ValueError):
        route.follow(x, y, z, z, dict(row, status="unconfirmed"), 48000)
