"""An alternative fit does not always improve a physical drum landmark."""
import numpy as np
import pytest

from superdj.pulse_conflict import keep_prior


@pytest.fixture
def case():
    rate, offset = 48000, 941
    t = 5000
    drums = np.zeros((9000, 2))
    drums[t:t+640] = np.sin(np.arange(640)[:, None]*.21)
    row = dict(reason="multiband", frame=t+offset, event=dict(
        matches=[dict(band=f, lag=0, corr=.925) for f in (2200, 6200)]))
    source = dict(reason="noise", frame=t+9)
    layer = dict(frame=t-2, reason="noise", evidence=dict(level=1850, innovation=3300, origins=4))
    change = dict(action="refinement", source_method="noise", drum_method="waveform",
                  timing_reference="original", prior_frame=t+offset, frame=t+offset+9)
    return row, change, source, layer, drums, rate, offset


def test_prior_beats_single_noise_change_and_checks_original_clock(case):
    row, p, source, layer, drums, rate, offset = case
    assert keep_prior(*case)
    for field in ("additional", "source_rise"):
        assert not keep_prior(row, dict(p, action=field), *case[2:])
    assert not keep_prior(row, dict(p, prior_frame=None), *case[2:])
    assert not keep_prior(*case[:-1], 0)
    layer["frame"] -= 9
    assert not keep_prior(*case)
    layer["frame"] += 9
    row["event"]["matches"][0]["lag"]=1
    assert not keep_prior(*case)


def test_tonal_difference_and_stereo_fit_need_same_front(case):
    row, p, source, layer, drums, rate, offset = case
    row["reason"]="masked_waveform"
    p.update(source_method="spectrum", frame=p["frame"]+21)
    layer["reason"]=source["reason"]="spectrum"
    source["evidence"]=dict(difference=dict(frame=5004, residual=.1, rise_ms=.87))
    layer["evidence"]["stereo"]=dict(frame=4998, residual=.018, rise_ms=.79)
    assert keep_prior(*case)
    layer["evidence"]["stereo"]["rise_ms"] += .4
    assert not keep_prior(*case)
    layer["evidence"]["stereo"]["rise_ms"] -= .4
    drums[:5000]=.95
    assert not keep_prior(*case)


def test_noise_does_not_override_two_matching_carriers(case):
    row, p, source, layer, drums, rate, offset = case
    fit = dict(frequency_hz=98, sensitivity_us=26., rise_ms=.79)
    row.update(reason="verified_ramp", event=dict(
        tone_fit=dict(source=fit,layer=dict(fit),shift=-2)))
    p.update(action="source_rise",frame=p["frame"]-31)
    layer.update(reason="spectrum", evidence=dict(peak_hz=100))
    assert keep_prior(*case)
    layer["evidence"]["peak_hz"]=198
    assert not keep_prior(*case)


def test_earlier_fit_needs_supported_sweep_and_close_ramp(case):
    row, p, source, layer, drums, rate, offset = case
    row.update(reason="verified_ramp", event=dict(
        prior_frame=row["frame"]-188, spread_samples=5, stereo_correlation=.99,
        prior=dict(method="sweep",sweep=dict(offset=186,rise_db=20.))))
    p.update(action="isolated_rise",source_method="spectrum",drum_method="spectrum",
             validation=dict(stereo_fit=True),frame=row["frame"]-20)
    assert keep_prior(*case)
    p["frame"]=row["frame"]+16
    assert not keep_prior(*case)
    p["frame"]=row["frame"]-20
    row["event"]["prior"]["sweep"]["offset"]=173
    assert not keep_prior(*case)
