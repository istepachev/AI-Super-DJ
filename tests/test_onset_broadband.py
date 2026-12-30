"""Broadband controls on independent noise, competing notes and real sample clocks."""
import numpy as np
import pytest

from superdj import onset_broadband as wide
from superdj import onset_inspection as oi

def scene(rate, shift=0, *, decay=.023, seed=103, ramp=.00005, gain=.12):
    guide = round(.18*rate)
    at = guide+shift
    rng = np.random.default_rng(seed)
    track = rng.normal(0., .0007, (2*guide, 2))
    t = np.arange(len(track)-at)/rate
    burst = rng.normal(0., gain, len(t))*np.exp(-t/decay)*np.minimum(1., (t+1./rate)/ramp)
    track[at:] += burst[:, None]*(.6, -.8)
    return track.astype("float32"), guide, round(rate*.14), at


@pytest.mark.parametrize("rate", [32000, 44100, 48000, 88200, 96000])
def test_attack_at_an_uncontrolled_noise_phase(rate):
    x, g, w, t = scene(rate, ramp=.0016)
    copy = x.copy()
    hit = wide.directional_burst(x, g, w, t-round(.018*rate), rate)
    assert hit["method"] == "directional_burst" and hit["advisory_only"]
    assert abs(hit["frame"]-t) <= 2
    assert len(hit["trials"]) == 24
    assert all(abs(q-t)*4000 <= rate for q in hit["trials"])
    assert [v["order"] for v in hit["views"]] == [5, 4, 7]
    assert all(len(v["fits"]) == 2 for v in hit["views"])
    np.testing.assert_array_equal(x, copy)


@pytest.mark.parametrize("shift", [-816, -24, 0, 24, 816])
def test_moved_transients_and_mirrored_channels(shift):
    x, g, w, t = scene(48000, shift, ramp=.00035)
    for z in (x, x[:, ::-1], x*-.4):
        hit = wide.directional_burst(z, g, w, t-1050, 48000)
        assert hit["frame"] == t
    assert wide.directional_burst(x[::-1], g, w, t-1050, 48000) is None


def test_preceding_note_silence_repetition_and_saturation_are_not_replacements():
    x, g, w, t = scene(48000, ramp=.00035)
    for prior in (None, t, t-9, t-24, t+950, t+w//2):
        assert wide.directional_burst(x, g, w, prior, 48000) is None
    rival = x+np.roll(x, 1560, axis=0)
    note = x.copy()
    time = np.arange(970)/48000
    note[t-1150:t-180] += .64*np.sin(2*np.pi*1020*time)[:, None]
    lost = x.copy()
    lost[t, 1] = np.nan
    for z in (rival, note, x*12., np.zeros_like(x), x[:, 0], lost):
        assert wide.directional_burst(z, g, w, t-1150, 48000) is None


def test_spectral_purity_stereo_motion_and_a_short_click_are_not_wide_noise():
    x, g, w, t = scene(48000, ramp=.00035)
    tone = x.copy()
    m = np.arange(len(tone)-t)/48000
    tone[t:] = (.15*np.cos(2*np.pi*8500*m)*np.exp(-m/.025))[:, None]
    crossing = x.copy()
    crossing[t+310:] *= [1, -1]
    short = x.copy()
    short[t+20:] *= .001
    for z in (tone, crossing, short):
        assert wide.directional_burst(z, g, w, t-1000, 48000) is None


def test_directional_burst_runs_only_after_the_previous_searches(monkeypatch):
    x, g, w, t = scene(48000, ramp=.00035)
    for name in ("corner_contact", "noise_start", "spatial_sweep", "noise_edge", "bass_step",
                 "burst_jump", "decay_contact", "harmonic_contact", "bass_contact",
                 "resonance_contact"):
        monkeypatch.setattr(oi, name, lambda *args, **kwargs: None)
    contact = oi.recheck_contact(x, g, w, t-1050, 48000)
    assert contact["frame"] == t and contact["method"] == "directional_burst"
    assert len(contact["trials"]) == 72
    monkeypatch.setattr(oi, "directional_burst",
                        lambda a, k, *args: wide.directional_burst(a, k, *args) if k <= g else None)
    assert oi.recheck_contact(x, g, w, t-1050, 48000) is None


@pytest.mark.parametrize("offset", [420, 550, 750, 950, 1560, 2120, 2720])
@pytest.mark.parametrize("direction", [-1, 1])
def test_second_burst_over_a_decay_cannot_hide_behind_the_louder_rise(offset, direction):
    x, g, w, t = scene(48000, ramp=.00035)
    y = scene(48000, ramp=.00035, seed=907)[0]
    for other in (x, y):
        pair = x+np.roll(other, direction*offset, axis=0)
        assert wide.directional_burst(pair, g, w, t-3000, 48000) is None
