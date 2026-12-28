"""Short sixteenth intervals need the same real evidence as slower music."""
from copy import deepcopy

import numpy as np
import pytest

from superdj.review_events import analyze_percussion, recover_narrow


def example(rate, meter, spacing):
    rng = np.random.default_rng(171)
    ticks = np.rint(rate*(.24+spacing*np.arange(4*meter*5))).astype(int)
    layer = np.zeros((int(ticks[-1]+rate*.25), 2), dtype=np.float32)
    cells = [dict(slot=i, guide=int(t), event=None, reason="no_verified_rise")
             for i, t in enumerate(ticks)]
    burst = rng.normal(0, .035, (round(.018*rate), 2))
    hits = {4*meter*bar+j: round(rate*(.014+j*.0013+bar*.00055))
            for bar in (0, 1, 2, 4) for j in range(4)}
    for i, shift in hits.items():
        start = int(ticks[i]+shift)
        layer[start:start+len(burst)] = burst
    source = layer+rng.normal(0, .011, layer.shape)
    return source, layer, cells, hits


@pytest.mark.parametrize("meter,spacing", [(3, .066), (4, .082)])
def test_narrow_bars_retain_all_subdivisions_and_skip_the_silent_bar(meter, spacing):
    rate = 24000
    x, y, cells, hits = example(rate, meter, spacing)
    origin = 117
    rows = recover_narrow(x, y[origin:], cells, rate, drum_start=origin,
                          beats_per_bar=meter, short_rises=False, fading_repeats=False)
    assert {i for i, row in enumerate(rows) if row.get("event")} == set(hits)
    for i, offset in hits.items():
        event = rows[i]["event"]
        assert abs(event["offset"]-offset)*1.e6 <= 250*rate
        assert event["method"] == "band_repeat"
        bars = {proof["peer"]//(4*meter) for proof in event["proof"]}
        assert len(bars) >= 2 and i//(4*meter) not in bars
    assert not any(row["event"] for row in cells)
    out = analyze_percussion(x, y, [c["guide"] for c in cells], rate,
                             beats_per_bar=meter)
    assert {i for i, row in enumerate(out) if row.get("event")} == set(hits)
    for i, offset in hits.items():
        assert abs(out[i]["event"]["offset"]-offset)*1.e6 <= 250*rate


def test_wrong_phase_and_missing_layer_dont_count_as_a_repeat():
    rate = 24000
    x, y, cells, hits = example(rate, 3, .069)
    for other in (np.roll(y, round(.017*rate), axis=0), np.zeros_like(y)):
        assert recover_narrow(x, other, cells, rate, beats_per_bar=3) == cells
    for i, key in enumerate(("locked", "manual", "clipped")):
        cells[i][key] = True
    cells[3].update(event=dict(method="old", offset=6),
                    frame=cells[3]["guide"]+6, reason="old")
    before = deepcopy(cells)
    out = recover_narrow(x, y, cells, rate, beats_per_bar=3)
    assert cells == before and out[:4] == before[:4]
    assert any(row.get("event") for row in out[4:])
    with pytest.raises(ValueError):
        recover_narrow(x, y, cells, rate, beats_per_bar=5)
    cells[7]["guide"] -= 350
    with pytest.raises(ValueError):
        recover_narrow(x, y, cells, rate)


def test_narrow_short_rises_leave_ambiguous_and_out_of_cell_positions_open():
    rate = 48000
    ticks = 9800+np.arange(8)*3090
    cells = [dict(slot=i, guide=int(t), event=None, reason="unobserved")
             for i, t in enumerate(ticks)]
    rng = np.random.default_rng(8791)
    x = np.zeros((43000, 2), dtype=np.float32)
    for i, shift in ((0, 990), (2, -880), (4, 1545)):
        at = ticks[i]+shift
        x[at:at+384] = rng.normal(0, .09, (384, 2))
    out = recover_narrow(x, x[81:], cells, rate, drum_start=81)
    assert [r['slot'] for r in out if r.get('event')] == [0, 2]
    assert abs(out[0]['event']['offset']-990) <= 6
    assert abs(out[2]['event']['offset']+880) <= 6
