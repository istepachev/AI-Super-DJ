"""Detect real jumps and reject the end of an attack ramp."""
import numpy as np
import pytest
from scipy.signal import butter, sosfilt

from superdj import onset_empty
from superdj.onset_step import bass_step


def _scene(rate, pan=(.6, -.8), hz=114., slope=0., second=False):
    rng = np.random.default_rng(42)
    at = round(rate*.15)
    n = 2*at
    x = sosfilt(butter(5, .50, output="sos"), rng.normal(0, .003, (n, 2)), axis=0)
    t = np.arange(n-at)/rate
    y = .32*np.sin(.8+2*np.pi*hz*t)*np.exp(-t/.016)
    if slope:
        y *= np.clip(t/slope, 0., 1.)
    x[at:] += y[:, None]*pan
    if second:
        delta = round(.003*rate)
        x[at+delta:] += y[:-delta, None]*pan
    return x, at


@pytest.mark.parametrize("rate", [32000, 44100, 48000, 88200, 96000])
@pytest.mark.parametrize("pan", [(.6, -.8), (-.8, -.6)])
def test_whitened_steps_follow_stereo_samples(rate, pan):
    x, t = _scene(rate, pan)
    original = x.copy()
    for shift in (-round(.017*rate), 0, round(.017*rate)):
        moved = np.roll(x, shift, axis=0)
        for previous in (None, t+shift-round(.001*rate)):
            report = bass_step(moved, t-123, round(.105*rate), previous, rate)
            assert report is not None and report["advisory_only"]
            assert report["frame"] == t+shift
            assert len(report["views"]) == len(report["bodies"]) == 3
            assert max(abs(p-t-shift) for p in report["trials"])*20000 <= rate
            assert all(b["hz"] in (100, 110, 120) for b in report["bodies"])
    assert np.array_equal(x, original)


@pytest.mark.parametrize("kwargs", [
    {"slope": .0015}, {"slope": .0004}, {"hz": 800}, {"hz": 3200},
    {"second": True}, {"pan": (0., 0.)},
])
def test_end_of_ramp_rival_and_other_instruments_are_not_bass_entries(kwargs):
    x, t = _scene(48000, **kwargs)
    assert bass_step(x, t, 5000, None, 48000) is None


def test_prior_outside_neighbourhood_and_unusable_audio_are_excluded():
    x, t = _scene(48000)
    for previous in (t+12, t, t+300, t-180, t-3000):
        assert bass_step(x, t, 5000, previous, 48000) is None
    assert bass_step(x, 100, 5000, None, 48000) is None
    assert bass_step(x, t, 500, None, 48000) is None
    assert bass_step(x[:, 0], t, 5000, None, 48000) is None
    assert bass_step(x, t, 5000, None, 16000) is None
    x[t-20, 1] = np.inf
    assert bass_step(x, t, 5000, None, 48000) is None


@pytest.mark.parametrize("rate", [32000, 44100, 48000, 88200, 96000])
def test_steps_in_empty_positions_agree_in_both_directions(rate):
    x, t = _scene(rate)
    width = round(.105*rate)
    for shift in (-round(.017*rate), 0, round(.017*rate)):
        moved = np.roll(x, shift, axis=0)
        report = onset_empty.isolated_step(moved, t-123, width, rate)
        assert report and report["frame"] == t+shift
        assert report["method"] == "isolated_step" and report["advisory_only"]
        assert all(v["frame"] == t+shift for v in report["edges"]+report["reverse"])
        assert all(v["strength"] >= 8 and v["ratio"] >= 2 for v in report["edges"])


def test_one_bright_rival_in_reverse_time_vetoes_the_point(monkeypatch):
    x, t = _scene(48000)
    original = onset_empty._scan

    def rival(*args):
        vote = original(*args)
        if vote["after"] and vote["order"] == 14:
            return dict(vote, frame=t+13, strength=10., ratio=3.)
        return vote

    monkeypatch.setattr(onset_empty, "_scan", rival)
    assert onset_empty.isolated_step(x, t, 5000, 48000) is None


def test_empty_cell_is_not_permission_to_use_a_click_or_an_edge():
    x, t = _scene(48000, pan=(0., 0.))
    x[t] = .4
    for guide in (0, t, len(x)-5):
        assert onset_empty.isolated_step(x, guide, 5000, 48000) is None
    x[t:] = .2
    assert onset_empty.isolated_step(x, t, 5000, 48000) is None
    assert onset_empty.isolated_step(np.zeros_like(x), t, 5000, 48000) is None
    x[t] = np.nan
    assert onset_empty.isolated_step(x, t, 5000, 48000) is None
