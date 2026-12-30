"""Independent stereo tests for weak precursors of noisy transients."""
import numpy as np
import pytest

from superdj import onset_inspection
from superdj.onset_noise_edge import noise_edge


def _scene(rate, direction=1):
    t = round(.052*rate)
    n = round(.12*rate)
    rng = np.random.default_rng(1285)
    x = rng.normal(0, .0007, (n, 2))
    length = round(.018*rate)
    burst = rng.normal(0, .07, length)*np.exp(-np.arange(length)/(.012*rate))
    x[t:t+length] += burst[:, None]*[direction, .4]
    return x, t


@pytest.mark.parametrize("rate", [32000, 44100, 48000, 88200, 96000])
def test_broadband_burst_after_precursor(rate):
    x, t = _scene(rate)
    ref = x.copy()
    prior = t-round(.00076*rate)
    width = round(.108*rate)
    for offset in (-round(.017*rate), 0, round(.017*rate)):
        shifted = np.roll(x, offset, axis=0)
        out = noise_edge(shifted, t+32+offset, width, prior+offset, rate)
        assert out and out["advisory_only"] and out["method"] == "noise_edge"
        assert out["frame"] == t+offset
        assert len(out["views"]) == 9
        assert len(out["trials"]) == 45
        assert all(abs(n-t-offset)*4000 <= rate for n in out["trials"])
        assert all(v["energy_ratio"] >= 100 for v in out["views"])
    assert np.array_equal(ref, x)


def test_refuse_unsupported_late_motion():
    x, t = _scene(48000)
    for prior in (None, 42, len(x)-42, t-8, t, t+76, t-200):
        assert noise_edge(x, t, 5000, prior, 48000) is None
    assert noise_edge(x, t-100, 155, t-37, 48000) is None
    assert noise_edge(x, t, 5000, t-37, 24000) is None
    assert noise_edge(x[:, 0], t, 5000, t-37, 48000) is None
    x[t, 0] = np.nan
    assert noise_edge(x, t, 5000, t-37, 48000) is None


@pytest.mark.parametrize("material", ["zero", "tone", "click", "stereo", "second"])
def test_no_isolated_noise_change(material):
    x, t = _scene(48000)
    if material == "second":
        x[t-20] = .05
    else:
        x[:] = 0.
        if material == "tone":
            x[t:, 0] = .3*np.sin(np.arange(len(x)-t)*1.8)
        elif material == "click":
            x[t] = .25
        elif material == "stereo":
            x[t:] = np.random.default_rng(5).normal(0, .07, x[t:].shape)
    assert noise_edge(x, t, 5000, t-37, 48000) is None


def test_previously_competing_mark_does_not_get_an_extra_vote(monkeypatch):
    x, t = _scene(48000)
    a = dict(method="corner", frame=t-40, trials=[t-40])
    b = dict(method="sweep", frame=t+14, trials=[t+14])
    monkeypatch.setattr(onset_inspection, "corner_contact", lambda *a1, **kw: a)
    monkeypatch.setattr(onset_inspection, "spatial_sweep", lambda *a1: b)
    monkeypatch.setattr(onset_inspection, "noise_start", lambda *a1: None)
    monkeypatch.setattr(onset_inspection, "noise_edge", lambda *a1: pytest.fail("overrode veto"))
    assert onset_inspection.recheck_contact(x, t, 5000, t-37, 48000) is None
