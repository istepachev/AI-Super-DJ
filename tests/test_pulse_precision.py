from copy import deepcopy

import pytest

from superdj.pulse_precision import precision_report


def _case(rate):
    windows = []
    positions = [
        (0, 0, 0, 0, 0),
        (0, 4, 12, 11, 12),
        (0, 0, 10, 10, 41),
        (0, None, None, None, None),
        (0, 0, 0, None, None),
    ]
    for j in range(5):
        start = j*211
        rows = []
        for i in range(48):
            g = (i+2)*5000-start
            delta = positions[i%5][j]
            rows.append(dict(slot=i, guide=g, frame=None if delta is None else g+delta,
                             event=None if delta is None else dict(offset=delta)))
        windows.append(dict(start=start, stop=300000, rows=rows))
    shift = round(.010375*rate)
    cells = [dict(slot=i, original=row["frame"], later=row["frame"],
                  earlier=row["frame"]-int(i%5==1), status="stable")
             for i, row in enumerate(windows[0]["rows"])]
    return windows, dict(status="measured", rate=rate, shift_samples=[-shift, shift], cells=cells)


@pytest.mark.parametrize("rate", [44100, 48000])
def test_joint_span_is_stricter_than_individual_checks(rate):
    windows, probe = _case(rate)
    saved = deepcopy((windows, probe))
    stats = precision_report(windows, probe, rate, beats_per_bar=3)
    assert stats["required_contexts"] == 4 and stats["summary"]["total"] == 48
    assert [c["total"] for c in stats["per_division"]] == [12]*4
    assert [c["total"] for c in stats["thirds"]] == [16]*3
    assert stats["cells"][0]["status"] == "same_sample"
    assert stats["cells"][1]["status"] == "combined_spread"
    assert stats["cells"][2]["status"] == "within_250us"
    assert stats["cells"][3]["status"] == "no_consensus"
    assert stats["cells"][4]["status"] == "insufficient_repeats"
    assert stats["cells"][12]["bar"] == 2
    assert saved == (windows, probe)


def test_origin_shift_and_the_context_count_are_checked():
    windows, probe = _case(48000)
    assert precision_report(windows[:1], probe, 48000)["status"] == "insufficient_contexts"
    assert precision_report(windows, None, 48000)["status"] == "missing_phase_evidence"
    probe["cells"][0]["earlier"] = None
    assert precision_report(windows, probe, 48000)["cells"][0]["status"] == "phase_unverified"
    probe["cells"][0]["original"] += 1
    with pytest.raises(ValueError):
        precision_report(windows, probe, 48000)
    probe["cells"][0]["original"] -= 1
    probe["window_start_frame"] = 1
    with pytest.raises(ValueError):
        precision_report(windows, probe, 48000)
