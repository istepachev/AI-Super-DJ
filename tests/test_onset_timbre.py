"""Onset times are the first nonzero sample, independent of the guide."""
import numpy as np
import pytest

from superdj.onset_timbre import _resolve, corner_contact


def _ring(rate, offset=0):
    rng = np.random.default_rng(16)
    n = round(.185*rate)+offset
    t = np.arange(round(.36*rate))-n
    y = rng.normal(0, .00001, (len(t), 2))
    carrier = np.cos(2*np.pi*t*160/rate+.47)*np.exp(-abs(t)/(rate*.05))
    y += np.outer(np.clip((t+1)/round(rate*.0008), 0, 1)*carrier, [.27, .14])
    return n, y.astype(np.float32)


@pytest.mark.parametrize("rate", [32000, 44100, 48000, 88200, 96000])
@pytest.mark.parametrize("seconds", [-.010375, 0., .010375])
def test_stereo_ring_tracks_the_pcm_even_when_the_guide_stays(rate, seconds):
    at, stereo = _ring(rate, round(seconds*rate))
    guide = round(.181*rate)
    kept = stereo.copy()
    result = corner_contact(stereo, guide, rate//9, None, rate)
    assert result["advisory_only"] is True
    assert result["side"] == "leading"
    assert result["frame"] == at
    assert [edge["frame"] for edge in result["edges"]] == [at]*3
    assert len(result["views"]) == 3
    assert all(abs(n-at)*4000 <= rate for n in result["trials"])
    np.testing.assert_array_equal(stereo, kept)
    assert corner_contact(stereo, guide, rate//9, at+rate//4000, rate) is None


def _pairs(start, rise):
    return [dict(temporal=dict(frame=start, rise_ms=rise),
                 spectral=dict(frame=start, rise_ms=rise)) for _ in range(3)]


def test_a_trailing_corner_requires_independent_starts_and_ends():
    edges = [dict(frame=100+i) for i in range(3)]
    views = _pairs(53, 1)
    assert _resolve(edges, views, 48000) == (53, "trailing", [53]*6)
    views[1]["temporal"]["frame"] += 7
    assert _resolve(edges, views, 48000) is None
    assert _resolve(edges, _pairs(53, .85), 48000) is None
    assert _resolve(edges, _pairs(153, 1), 48000) is None


def test_preserve_full_range_at_a_quarter_millisecond():
    edges = [dict(frame=97+i) for i in range(3)]
    assert _resolve(edges, _pairs(109, 1), 48000)[0] == 98
    assert _resolve(edges, _pairs(110, 1), 48000) is None


def test_no_marker_for_silence_sustained_tone_noise_or_incomplete_context():
    at, stereo = _ring(48000)
    tone = np.outer(np.sin(.025*np.arange(len(stereo))), [.23, -.15])
    noise = np.random.default_rng(42).normal(0, .04, stereo.shape)
    for x in (np.zeros_like(stereo), tone, noise):
        assert corner_contact(x, at, 5800, None, 48000) is None
    for guide in (0, len(stereo)-100, at+3500):
        assert corner_contact(stereo, guide, 5800, None, 48000) is None
    for rate in (20000, 192000):
        assert corner_contact(stereo, at, 5800, None, rate) is None
