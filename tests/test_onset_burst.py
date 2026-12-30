"""Known diffuse rising fronts, opposite stereo polarity and real vetoes."""
import numpy as np
import pytest

from superdj.onset_burst import _sustained, noise_start


def _noise(rate, key=319):
    rng = np.random.default_rng(key)
    guide = round(rate*.14)
    start = guide+round(.004*rate)
    ramp = .00155
    size = round(.27*rate)
    stereo = rng.normal(0, .0005, (size, 2))
    t = np.arange(size-start)/rate
    sound = rng.normal(0, .09, len(t))*np.clip((t+1/rate)/ramp, 0, 1)*np.exp(-t/.021)
    stereo[start:] += np.outer(sound, [.75, -.5])
    return stereo.astype(np.float32), guide, start


@pytest.mark.parametrize("rate", [32000, 44100, 48000, 88200, 96000])
@pytest.mark.parametrize("seconds", [-.010375, 0., .010375])
def test_noise_front_moves_in_the_recording_not_with_the_guide(rate, seconds):
    pcm, guide, start = _noise(rate)
    shift = round(seconds*rate)
    at = start+shift
    stereo = np.roll(pcm, shift, axis=0)
    prior = at+round(.0025*rate)
    result = noise_start(stereo, guide, round(rate*.11), prior, rate)
    assert result["advisory_only"] is True
    assert (max(result["trials"])-min(result["trials"]))*4000 <= rate
    assert abs(result["frame"]-at)*4000 <= rate
    assert [v["order"] for v in result["views"]] == [2, 4]
    assert len(result["trials"]) == 12
    assert all(v["gap"] >= 8 for view in result["views"] for v in view["fits"])


def test_no_new_mark_or_shift_to_an_earlier_separate_attack():
    pcm, guide, at = _noise(48000)
    for prior in (None, at-300, at-10, at, at+9, at+550):
        assert noise_start(pcm, guide, 5200, prior, 48000) is None
    for pos in (0, len(pcm)-10):
        assert noise_start(pcm, pos, 5200, pos+2, 48000) is None
    for rate in (20000, 192000):
        assert noise_start(pcm, guide, 5200, at+60, rate) is None
    for control in (np.zeros_like(pcm),
                    np.random.default_rng(42).normal(0, .003, pcm.shape)):
        assert noise_start(control, guide, 5200, at+60, 48000) is None


def test_a_click_gap_or_second_source_cannot_establish_continuity():
    pcm, guide, at = _noise(48000)
    assert _sustained(pcm, at, at+370, 48000)
    gap = pcm.copy()
    gap[at+145:at+250] = 0.
    assert _sustained(gap, at, at+370, 48000) is None
    crossed = pcm.copy()
    crossed[at+300:] = crossed[at+300:, ::-1]
    assert _sustained(crossed, at, at+370, 48000) is None
    click = np.zeros_like(pcm)
    click[at] = [1., -1.]
    assert noise_start(click, guide, 5200, at+140, 48000) is None
