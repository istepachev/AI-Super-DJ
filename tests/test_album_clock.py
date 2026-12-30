"""Meter-aware controls in the actual 44.1 kHz render coordinate system."""
from collections import Counter
import copy
from fractions import Fraction

import pytest

from tools import album_clock as clock
from tools import benchmark_album_history as archive


def regular(ratio=1):
    y = [6400*k for k in range(17)]
    x = [13000+value for value in y]
    return dict(x=x, ratio=ratio, extra=None), y


@pytest.mark.parametrize("factor", [.5, 1, 2])
def test_time_domain_interpolation_never_creates_observations(factor):
    lane, y = regular(factor)
    before = copy.deepcopy(lane)
    anchors, plans = clock.clocks(lane, y)
    assert ("natural" in plans) == (factor != 1)
    timeline = plans.get("natural", plans["project"])
    assert len(timeline[0]) == int(factor*16)+1
    empty = [[None, "no_verified_rise"] for _ in timeline[0][:-1]]
    rows = clock.project(empty, timeline, anchors)
    assert all(v["status"] == "unconfirmed" and v["target"] is None for v in rows)
    event = [[3, "earlier"]]*len(empty)
    actual = clock.project(event, timeline, anchors)
    assert all(v["target"] == v["grid"]+3 for v in actual)
    assert lane == before


def test_native_trim_can_differ_from_intended_anchors_without_rewriting_them():
    lane, y = regular()
    lane["x"][4] += 33
    anchors, plans = clock.clocks(lane, y)
    native = clock.map_deck(anchors, "a", True)
    beats = [[0, "source"]]*16
    first = clock.project(beats, plans["project"], native)
    second = clock.project(beats, plans["project"], anchors)
    assert first[4]["target"] == first[4]["grid"]+33
    assert second[4]["target"] == second[4]["grid"]
    lane["x"][4] += 12
    with pytest.raises(ValueError):
        clock.map_deck((lane["x"], y), "a", True)


def test_native_tail_and_head_reference_opposite_endpoints():
    lane, y = regular()
    lane["x"][0] += 3
    anchors, plans = clock.clocks(lane, y)
    assert clock.map_deck(anchors, "a", True)[0][0] == 13003
    assert clock.map_deck(anchors, "b", True)[0][0] == 13000
    events = [[-1, "boundary"]]*16
    assert clock.project(events, plans["project"], anchors)[0]["status"] == "outside_clip"
    with pytest.raises(ValueError):
        clock.project(events[:-1], plans["project"], anchors)


def test_source_and_render_clocks_use_the_original_ternary_knots():
    lane, y = regular(1.5)
    ticks = sorted(set(range(0, 49, 3)) | set(range(0, 49, 8)))
    yy = [round(Fraction(t*6400, 3)) for t in ticks]
    xx = [13000+t+(21 if i == 2 else 0) for i, t in enumerate(yy)]
    lane["extra"] = [xx, yy]
    anchors, plans = clock.clocks(lane, y)
    source, output = plans["natural"]
    assert plans["project"][0][2] == lane["x"][2]+21
    assert len(source) == len(output) == 25
    assert source[::4] == [xx[ticks.index(i)] for i in range(0, 49, 8)]
    assert output[::4] == [yy[ticks.index(i)] for i in range(0, 49, 8)]
    assert anchors == (xx, yy)
    assert len(lane["x"]) == 17
    yy[1] += 1
    with pytest.raises(ValueError):
        clock.clocks(lane, y)


def test_all_75_selected_arcs_preserve_both_meters_and_each_terminal_boundary():
    totals = Counter()
    for _, row in archive.members(archive.read_bank()):
        if not row["selection"]:
            continue
        for side in "ab":
            lane = row[side]
            anchors, grids = clock.clocks(lane, row["y"])
            assert grids["project"][1] == row["y"]
            for name, (x, y) in grids.items():
                assert x[0] == anchors[0][0] and x[-1] == anchors[0][-1]
                assert y[0] == 0 and y[-1] == anchors[1][-1]
                totals[name] += len(y)-1
                totals[name+"_tracks"] += 1
    assert totals == dict(project=17280, natural=2968, project_tracks=150, natural_tracks=30)
