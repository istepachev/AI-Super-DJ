import pytest

from superdj.pulse_drift import texture_drift


def rows(rate=48000, meter=4, model=0, step=-3, part=0, bars=12,
         origin=0, offset=0, changes=None, bounds=(0, 0)):
    out = []
    for i in range(bars):
        q = i*meter
        g = origin+rate+i*meter*rate//2+part*rate//8
        f = g+offset+step*q+(changes or {}).get(i, 0)
        out.append(dict(slot=q*4+part, frame=f, guide=g, model=model,
                        corroborating_frames=[f+v for v in bounds]))
    return out


@pytest.mark.parametrize("rate,meter,part", [(16000, 3, 0), (44100, 4, 1),
                                             (48000, 4, 2), (96000, 3, 3)])
def test_drift_between_bars_and_large_absolute_positions(rate, meter, part):
    cells = rows(rate, meter, part=part, origin=2**57, offset=550)
    result = texture_drift(cells[::-1], rate, beats_per_bar=meter)
    assert result["review_tempo"] and result["advisory_only"]
    summary, = result["groups"]
    assert summary["status"] == "drift"
    assert summary["samples_per_quarter"] == -3 and summary["subdivision"] == part
    assert summary["guide_bpm"] == 120 and summary["pattern_bpm"] > 120
    assert summary["change_us"] == -3*11*meter*1_000_000/rate
    assert summary["held_out"] == 12 and summary["max_prediction_us"] == 0


def test_constant_offset_and_mixed_subdivisions_do_not_change_tempo():
    cells = rows(step=0, offset=2400)+rows(step=0, part=1, offset=-2400)
    result = texture_drift(cells, 48000, beats_per_bar=4)
    assert not result["review_tempo"]
    assert [r["status"] for r in result["groups"]] == ["no_confirmed_drift"]*2
    sparse = rows(step=15, bars=5)
    assert texture_drift(sparse, 48000, beats_per_bar=4)["groups"][0]["status"] == "few_bars"
    assert not texture_drift([], 48000, beats_per_bar=4)["review_tempo"]


def test_every_bar_is_held_out_including_other_beats_of_same_bar():
    cells = rows(step=5, bars=6, bounds=(-3, 3))
    for k in (0, 1, 2):
        cell = cells[k]
        other = dict(cell, slot=cell["slot"]+4, frame=cell["frame"]+24000+5,
                     guide=cell["guide"]+24000,
                     corroborating_frames=[cell["frame"]+24002, cell["frame"]+24008])
        cells.append(other)
    result = texture_drift(cells, 48000, beats_per_bar=4)["groups"][0]
    assert result["bars"] == 6 and result["held_out"] == 9
    assert result["max_prediction_us"] == 62.5
    cells[-1]["corroborating_frames"][1] += 5
    assert texture_drift(cells, 48000, beats_per_bar=4)["groups"][0]["max_prediction_us"] > 62.5


def test_one_bad_attack_and_reversing_trend_are_not_accepted():
    for changes in ({5: 400}, {i: (-1)**i*85 for i in range(12)}):
        rec = texture_drift(rows(changes=changes), 48000, beats_per_bar=4)
        assert not rec["review_tempo"]
        assert rec["groups"][0]["status"] == "inconsistent"


def test_recheck_spacing_is_never_a_precise_validation():
    q = rows(step=-50, changes={3: 15})+rows(step=7, model=1)
    result = texture_drift(q, 48000, beats_per_bar=4)
    assert result["review_tempo"] and result["opposing_directions"]
    assert [v["status"] for v in result["groups"]] == ["recheck_spacing", "drift"]
    assert result["groups"][0]["max_prediction_us"] == 312.5


def test_long_recording_keeps_all_out_of_fold_residuals():
    data = rows(step=12, bars=203, changes={129: 13})
    case = texture_drift(data, 48000, beats_per_bar=4)["groups"][0]
    assert case["held_out"] == 203 and case["max_prediction_us"] > 250
    assert case["status"] == "recheck_spacing"
    assert texture_drift(data, 48000, beats_per_bar=4)["review_tempo"]


def test_invalid_and_conflicting_observations():
    data = rows()
    for cells in (data+data, None, [None], [dict(data[0], slot=False)],
                  [dict(data[0], corroborating_frames=[47980, 48000])],
                  data+[dict(data[-1], model=2, guide=60)],
                  [data[0], dict(data[1], guide=0)],
                  [data[0], dict(data[1], frame=55, corroborating_frames=[55, 55])]):
        with pytest.raises(ValueError):
            texture_drift(cells, 48000, beats_per_bar=4)
    for r, m in ((0, 4), (48000, 5), (48000., 4), (48000, False)):
        with pytest.raises(ValueError):
            texture_drift(data, r, beats_per_bar=m)
