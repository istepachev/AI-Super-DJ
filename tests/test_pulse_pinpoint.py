"""An identified drum and a repeat in the recording are both necessary."""
import copy
import json

import numpy as np
import pytest

from superdj.pulse_pinpoint import refine_recurrent


def _fixture(meter=4, rate=48000, count=7):
    ticks = np.arange(4*meter*8)*(rate//8)+rate//3
    rng = np.random.default_rng(rate+meter)
    src = rng.normal(0, .0009, size=(ticks[-1]+rate//3, 2)).astype(np.float32)
    layer = rng.normal(0, .0004, size=src.shape).astype(np.float32)
    rows = [dict(slot=i, guide=int(t), event=None, reason="unconfirmed") for i, t in enumerate(ticks)]
    expected = {}
    for bar in range(count):
        for div in range(4):
            i = bar*4*meter+div
            at = int(ticks[i])+round(rate*.005)+bar%3
            for signal in (src, layer):
                signal[at:at+rate//250] += [.22, -.125]
            t = at-round(rate*.00036)
            prior = dict(method="recurrent", offset=t-int(ticks[i]), raw_agreement=True,
                         matches=[dict(band=b, lag=0, corr=.98, gap=.7) for b in (140, 2200, 6200)])
            event = dict(prior=prior, method="local_prediction") if div==1 else prior
            rows[i].update(frame=t, event=event, reason=event["method"])
            expected[i] = at
    return src, layer, rows, expected


@pytest.mark.parametrize("meter,rate", [(3,44100), (4,48000)])
def test_unique_percussion_at_every_subdivision(meter, rate):
    src, layer, rows, expected = _fixture(meter,rate)
    before = copy.deepcopy(rows)
    origin = rate//10
    for shift in (-.010375, 0, .010375):
        moved = [dict(p, guide=p["guide"]+round(shift*rate)) for p in rows]
        result = refine_recurrent(src, layer[origin:], moved, rate,
                                  drum_start=origin, beats_per_bar=meter)
        assert [p["slot"] for p in result if p.get("frame")] == list(expected)
        json.dumps(result, allow_nan=False)
        for i, t in expected.items():
            assert result[i]["frame"] == t
            e = result[i]["event"]
            assert e["prior_frame"] == rows[i]["frame"]
            assert e["offset"] == t-moved[i]["guide"]
            assert len({k//(4*meter) for k in e["other_slots"]}) >= 3
            assert len(e["stereo"]) == 2
            assert all(p["lag"] == 0 for p in e["stereo"])
    assert rows == before


def test_repeated_discontinuity_cannot_supply_a_missing_or_misaligned_drum():
    src, layer, rows, expected = _fixture()
    for shift in (-816, -48, -17, 17, 48, 816):
        assert refine_recurrent(src, np.roll(layer, shift, axis=0), rows, 48000) == rows
    for damage in (np.zeros_like(src), -layer, layer[:,::-1]):
        assert refine_recurrent(src, damage, rows, 48000) == rows
    for i, t in expected.items():
        rows[i]["frame"] = t-25
    assert refine_recurrent(src, layer, rows, 48000) == rows


def test_no_overwrites_locks_rivals_low_band_limited_repeats_or_the_wrong_phase():
    src, y, rows, _ = _fixture()
    rows[0].update(locked=True)
    rows[1]["event"]["prior"].update(manual=True)
    rows[2]["event"]["matches"][-1].update(lag=-5)
    rows[3].update(secondary_onsets=[dict(frame=rows[3]["frame"]+300)])
    rows[16].update(reason="digital_start")
    rows[17]["event"].update(close_pair=True)
    rows[18].pop("frame")
    rows[19]["event"]["matches"][1].update(corr=.70)
    rows[32].update(clipped=True)
    rows[33]["event"]["prior"]["matches"][2].update(gap=.01)
    rows[34].update(bass_body=True)
    rows[35]["event"].update(raw_agreement=False)
    revised = refine_recurrent(src, y, rows, 48000)
    assert revised[:36] == rows[:36]
    assert revised[48:] != rows[48:]
    src, y, rows, _ = _fixture(count=3)
    assert refine_recurrent(src, y, rows, 48000) == rows

def _spectral(meter=4, rate=48000):
    src, layer, rows, expected = _fixture(meter, rate)
    for i, t in expected.items():
        first = rows[i]["frame"]
        prior = dict(method="multiband", offset=first-rows[i]["guide"], raw_agreement=True,
                     matches=[dict(band=b, lag=0, corr=.98, gap=.7) for b in (140, 2200, 6200)])
        later = t+round(.0028*rate)
        proof = dict(action="refinement", source_method="spectrum", timing_reference="original",
                     drum_method="waveform", validation=dict(method="waveform"),
                     frame=later, prior_frame=first, slot=i)
        event = dict(prior=prior, method="original_stereo", raw_agreement=True, prior_frame=first,
                     proof=proof, offset=later-rows[i]["guide"])
        rows[i].update(frame=later, event=event, reason=event["method"])
    return src, layer, rows, expected


@pytest.mark.parametrize("meter,rate", [(3,44100), (4,48000)])
def test_first_transient_preserves_spectral_time_without_counting_a_second_drum(meter, rate):
    src, layer, rows, expected = _spectral(meter, rate)
    before = copy.deepcopy(rows)
    origin = rate//10
    result = refine_recurrent(src, layer[origin:], rows, rate, drum_start=origin, beats_per_bar=meter)
    assert rows == before
    assert [i for i, row in enumerate(result) if row.get("frame")] == list(expected)
    for i, t in expected.items():
        event = result[i]["event"]
        assert result[i]["frame"] == t and result[i]["reason"] == "recurring_slope"
        assert event["prior"] == rows[i]["event"]
        assert event["spectral_frame"] == rows[i]["frame"]
        assert event["initial_frame"] == rows[i]["event"]["prior_frame"]
        assert len(event["rejected_drum_shifts"]) == 4
        assert not result[i].get("secondary_onsets")
    json.dumps(result, allow_nan=False)


def test_late_spectrum_does_not_override_edits_other_hits_or_unrelated_layers():
    src, layer, rows, expected = _spectral()
    for shift in (-816, -24, 24, 816):
        assert refine_recurrent(src, np.roll(layer, shift, axis=0), rows, 48000) == rows
    for other in (np.zeros_like(src), -layer, layer[:, ::-1]):
        assert refine_recurrent(src, other, rows, 48000) == rows
    for k, i in enumerate(expected):
        row = rows[i]
        e = row["event"]
        if k % 7 == 0:
            e["prior"]["manual"] = True
        elif k % 7 == 1:
            row["secondary_onsets"] = [dict(frame=row["frame"]+300)]
        elif k % 7 == 2:
            e["proof"]["source_method"] = "step"
        elif k % 7 == 3:
            e["prior"]["matches"][1]["gap"] = .01
        elif k % 7 == 4:
            e["locked"] = True
        elif k % 7 == 5:
            row["close_pair"] = True
        else:
            e["proof"]["frame"] += 1
    assert refine_recurrent(src, layer, rows, 48000) == rows


def test_repeated_shifted_layer_does_not_pass_negative_controls():
    src, layer, rows, expected = _spectral()
    for t in expected.values():
        for offset in (-816, 816):
            layer[t+offset:t+offset+192] += [.22, -.125]
    assert refine_recurrent(src, layer, rows, 48000) == rows
