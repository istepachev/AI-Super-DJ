from copy import deepcopy

import pytest

from superdj.pulse_companions import companion_offsets


def observation(slot, lag, shape=None, spread=0):
    guide = 10000+7000*slot
    frame = guide+lag
    item = dict(slot=slot, frame=frame, guide=guide,
                corroborating_frames=[frame-spread, frame+spread])
    if shape is not None:
        item["model"] = shape
    return item


def recording(meter, positions=6, earlier=-1080):
    slots = [4*n*meter+4 for n in range(positions)]
    primary = [observation(k, 3) for k in slots[:-1]]
    additional = [observation(k, 3+earlier, 1, 2) for k in slots]
    return primary, additional


@pytest.mark.parametrize("rate,meter,offset", [(48000, 4, -1354), (44100, 3, 250), (96000, 3, -789)])
def test_leave_out_complete_bar_and_keep_missing_primary(rate, meter, offset):
    p, q = recording(meter, earlier=offset)
    ref = deepcopy((p, q))
    result = companion_offsets(p, q, rate, beats_per_bar=meter)
    assert (p, q) == ref
    assert result["advisory_only"] and not result["skipped"]
    assert len(result["cells"]) == 6
    for hit in result["cells"]:
        assert hit["relative_samples"] == hit["reference"] == offset
        assert all(t//(4*meter) != hit["slot"]//(4*meter) for t in hit["peers"])
    last = result["cells"][-1]
    assert last["primary_frame"] is None and last["kind"] == "secondary_only"
    assert last["uncertainty_samples"] == 8
    assert result["cells"][2]["kind"] == "observed_pair"


def test_repeated_hits_in_one_bar_do_not_raise_support():
    p, q = recording(4, 4)
    for k in [0, 8, 12, 16, 24]:
        p.append(observation(k, 3))
        q.append(observation(k, -1077, 1))
    out = companion_offsets(p, q, 48000, beats_per_bar=4)
    assert not out["cells"] and all(z["bars"] < 4 for z in out["skipped"])


def test_offset_outlier_invalidates_its_own_result_and_predictions():
    p, q = recording(4)
    q[2] = observation(q[2]["slot"], -1053, 1)
    out = companion_offsets(p, q, 48000, beats_per_bar=4)
    assert not out["cells"]
    assert {t["reason"] for t in out["skipped"]} == {"ambiguous_separation"}


def test_other_model_or_subdivision_does_not_confirm_a_missing_beat():
    p, q = recording(4)
    q.extend([observation(q[-1]["slot"], -1090, 2),
              observation(q[-1]["slot"]+1, -1080, 1)])
    out = companion_offsets(p, q, 48000, beats_per_bar=4)
    assert len(out["cells"]) == 6 and len(out["skipped"]) == 2


def test_reject_cumulative_uncertainty_or_extrapolating_long_rest():
    p, q = recording(4)
    q[-1] = observation(q[-1]["slot"], -1077, 1, 5)
    q.append(observation(212, -1077, 1))
    out = companion_offsets(p, q, 48000, beats_per_bar=4)
    assert [t["reason"] for t in out["skipped"]] == [
        "uncertain_prediction", "insufficient_nearby_bars"]


@pytest.mark.parametrize("fault", ["slot", "frame", "guide", "wide", "duplicate", "model", "rate", "meter"])
def test_require_same_grid_and_unambiguous_input(fault):
    p, q = recording(4)
    if fault == "wide":
        q[0]["corroborating_frames"][1] += 15
    elif fault == "duplicate":
        p.append(p[0])
    elif fault in ("slot", "frame", "model"):
        q[1][fault] = True
    elif fault == "guide":
        q[0]["guide"] += 1
    with pytest.raises(ValueError):
        companion_offsets(p, q, 0 if fault == "rate" else 48000,
                          beats_per_bar=5 if fault == "meter" else 4)
