"""Cross-window preview never overrides an observation, veto or boundary."""
from copy import deepcopy

import pytest

from superdj.onset_clock import inspect_controls


def evidence(rate=48000, meter=4):
    x = [rate+i*round(rate*.12)+i*i for i in range(1+8*meter)]
    y = [2*rate+j*round(rate*.121) for j in range(len(x))]
    passes, views = [], []
    for c in range(5):
        start = c*1103
        scan = dict(start=start, stop=x[-1]+100+7*c)
        view = dict(scan)
        scan["rows"], view["cells"] = [], []
        for i, guide in enumerate(x[:-1]):
            point = dict(slot=i, guide=guide-start)
            hit = dict(point, frame=guide-start-50, event=dict(method="tap", offset=-50))
            scan["rows"].append(hit)
            view["cells"].append(dict(point, status="unchanged", first=hit["frame"]))
        passes.append(scan)
        views.append(view)
    points = [dict(slot=i, guide=t, frame=t-50) for i, t in enumerate(x[:-1])]
    return x, y, passes, views, points, rate


@pytest.mark.parametrize("rate", [16000, 44100, 48000, 96000])
@pytest.mark.parametrize("meter", [3, 4])
def test_control_preview_uses_source_origin_and_retains_irregular_grids(rate, meter):
    args = evidence(rate, meter)
    old = deepcopy(args)
    x, y = args[:2]
    result = inspect_controls(*args)
    assert result["advisory_only"] and not result["playback_changed"]
    assert args == old and result["target_frames"] == y
    assert result["source_frames"] == [x[0], *(t-50 for t in x[1:-1]), x[-1]]
    assert result["selected"] == [[i, -50, "tap"] for i in range(1, 8*meter)]


def test_a_single_disagreement_or_lock_blocks_the_control_but_not_its_neighbours():
    x, y, passes, views, points, rate = evidence()
    end = passes[-1]["rows"]
    end[1]["event"]["locked"] = True
    end[2]["secondary_onsets"] = [{"frame": end[2]["frame"]+33}]
    end[3]["clipped"] = True
    views[-1]["cells"][4].update(status="paired_review", first=end[4]["frame"]+13)
    for i, delta in [(5, 12), (6, -13)]:
        end[i]["frame"] += delta
        end[i]["event"]["offset"] += delta
    for j in (2, 4):
        passes[j]["rows"][7].update(frame=None, event=None)
    end[8].update(frame=None, event=None)
    points[9]["frame"] = None
    passes[0]["rows"][10].update(frame=None, event=None)
    out = inspect_controls(x, y, passes, views, points, rate)
    assert out["vetoes"] == [
        [1, "protected_or_competing"], [2, "protected_or_competing"],
        [3, "protected_or_competing"], [4, "different_instrument"], [6, "disagreement"],
        [7, "insufficient_votes"], [9, "unconfirmed"], [10, "unconfirmed"]]
    for slot, _ in out["vetoes"]:
        assert out["source_frames"][slot] == x[slot]
    assert out["source_frames"][5] == x[5]-50
    assert out["source_frames"][8] == x[8]-50


@pytest.mark.parametrize("field", ["duplicate", "guide", "local", "origin", "old",
                                   "missing", "interval", "slot", "offset"])
def test_corrupt_evidence_is_not_a_preview(field):
    x, y, passes, views, points, rate = evidence()
    if field == "duplicate":
        passes[2], views[2] = passes[-1], views[-1]
    elif field == "guide":
        views[-1]["cells"][14]["guide"] += 1
    elif field == "local":
        passes[1]["rows"][2]["frame"] += 1
    elif field == "origin":
        passes[2]["start"] += 1
    elif field == "old":
        points[-1]["guide"] -= 1
    elif field == "missing":
        views.pop()
    elif field == "interval":
        x[-1] = x[-2]
    elif field == "slot":
        points[1]["slot"] = True
    else:
        passes[2]["rows"][1]["event"]["offset"] = None
    with pytest.raises(ValueError):
        inspect_controls(x, y, passes, views, points, rate)


def test_too_short_destination_does_not_remove_the_source_report():
    args = evidence()
    args[1][1] = args[1][0]+2400
    result = inspect_controls(*args)
    assert result["unavailable"] == "short_interval"
    assert not result["selected"] and not result["playback_changed"]
