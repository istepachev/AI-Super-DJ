"""An audible tail is not necessarily a second attack."""
import numpy as np
import pytest

from superdj import attack_arbitration as gate
from superdj import onset_inspection as late


@pytest.mark.parametrize("rate", [32000, 44100, 48000, 96000])
def test_ringing_candidate_needs_a_new_edge(rate):
    rng = np.random.default_rng(rate)
    t = rate // 8
    wave = rng.normal(0., .0002, (2*t, 2)).astype("f")
    wave[t-rate//32:] *= 100
    # Another estimate near the same sustained noise must not win.
    assert not gate.new_noise_edge(wave, t, rate)
    assert not gate.new_noise_edge(wave, 0, rate)
    assert not gate.new_noise_edge(wave, len(wave)-2, rate)
    wave[t:] *= 10
    for stereo in (wave, -wave[:, ::-1], wave*.5):
        assert gate.new_noise_edge(stereo, t, rate)
        assert not gate.new_noise_edge(stereo, t+rate//32, rate)


@pytest.mark.parametrize("rate", [32000, 44100, 48000, 96000])
def test_sweep_on_a_falling_body_needs_independent_evidence(rate):
    rng = np.random.default_rng(rate)
    t = rate // 4
    wave = rng.normal(0., .0125, (t*2, 2))
    wave[t:] *= .05
    offer = dict(method="spectrum", frame=t)
    veto = gate.conflict(wave, rate, t+rate//250, "outer_sweep", offer)
    assert veto == dict(reason="sweep_without_rise", prior=t+rate//250,
                        proposed=t, method="spectrum")
    assert gate.conflict(wave[::-1], rate, t+rate//250, "outer_sweep", offer) is None
    assert gate.conflict(wave, rate, t+rate//250, "multiband", offer) is None


@pytest.mark.parametrize("rate", [32000, 44100, 48000, 96000])
def test_overlap_decisions_are_native_integer_comparisons(rate):
    t = rate // 8
    candidate = dict(method="bass_slope", frame=t+rate//4000)
    assert gate.conflict(None, rate, t, "projected_stereo", candidate) is None
    assert gate.conflict(None, rate, t, "joint_stereo", candidate)
    for n, reason, method, label in [
            (rate//4000, "original_stereo", "bass_slope", "slope_inside_stereo"),
            (rate//2000, "masked_waveform", "tonal_decay", "decay_inside_waveform")]:
        why = gate.conflict(None, rate, t, reason, dict(method=method, frame=t+n))
        assert why["reason"] == label
        assert gate.conflict(None, rate, t, reason, dict(method=method, frame=t+n+1)) is None
        assert gate.conflict(None, rate, t, "short_prediction", dict(method=method, frame=t+n)) is None


def test_late_review_preserves_the_evidence_of_a_disagreement(monkeypatch):
    prior, proposed = 5000, 5018
    pick = dict(method="tonal_decay", frame=proposed, trials=[proposed]*6)
    monkeypatch.setattr(late, "recheck_contact", lambda *args: pick)
    cells = [dict(original=prior, first=prior, status="unchanged"),
             dict(original=None, first=None, status="protected")]
    obs = [dict(reason="masked_waveform"), dict(reason="multiband")]
    late.inspect_remaining(None, [5150, 10600], cells, 48000, observations=obs)
    assert cells[0]["first"] == cells[0]["original"] == prior
    assert cells[0]["status"] == "unchanged"
    assert cells[0]["refused_proposal"] == pick
    assert cells[0]["stereo_veto"]["reason"] == "decay_inside_waveform"
    assert "proposal" not in cells[0]
    assert "refused_proposal" not in cells[1]
    monkeypatch.setattr(late, "recheck_contact", lambda *args: pytest.fail("veto must persist"))
    late.inspect_remaining(None, [5150, 10600], cells, 48000, observations=obs)
