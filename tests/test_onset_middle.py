"""An arrangement stress test must not grant final approval or use a saved mix."""
import numpy as np
import pytest

from superdj import onset_foreground as screen
from superdj import mid_energy, mixing, onset_middle as mid
from tools.review_deck_transport import pcm_id


def scene():
    rate = 32000
    stamps = list(range(0, 32*4000+1, 4000))
    n = stamps[-1]
    audio = np.random.default_rng(411).normal(0., .045, size=(2, n, 2)).astype("float32")
    plan = dict(schema="dry-pair-clock-v1", rate=rate)
    for s, signal in zip("ab", audio):
        signal[48000:48080] *= 3.
        key = pcm_id(signal)
        plan[s] = dict(source_pcm=key, deck_pcm=key,
                       cells=[[f, "drums", 0, 0] if i == 12 else [f, "unconfirmed", None, 0]
                              for i, f in enumerate(stamps[:-1])],
                       source_frames=stamps.copy(), output_frames=stamps.copy(), pins=[])
    return rate, audio, plan


def test_strength_sweep_matches_zero_and_preserves_every_sample_outside_middle():
    rate, (a, b), plan = scene()
    marks = plan["a"]["output_frames"]
    control, proof = screen.probe(a, b, marks, rate)
    phase = np.interp(np.arange(len(a)), marks, np.arange(len(marks))*.25)/proof["beats"]
    phase[-1] = 1.
    curves, _ = mixing.envelopes(len(a), proof["beats"], beat_phase=phase, style="zhilin")
    _, mid_a, _ = mixing.split_bands(a, rate, 180.)
    _, mid_b, _ = mixing.split_bands(b, rate, 180.)
    x, y = a.copy(), b.copy()
    visited = []
    for k, version in mid.specimens(a, b, marks, rate):
        visited.append(k)
        if k == 0:
            np.testing.assert_array_equal(version, control)
        else:
            assert np.max(abs(version-control)) > .0001
        config = dict(law=mid_energy.LAW, applied=k != 0, strength=k/8.,
                      maximum_source_gain=1., maximum_pair_gain_sum=2.**.5, frames=len(a))
        law = mid_energy.apply_report(curves, dict(adaptive_mid_energy=config))
        delta = (mid_a*(law["mid_out"]-curves["mid_out"])+
                 mid_b*(law["mid_in"]-curves["mid_in"]))
        np.testing.assert_allclose(version-control, delta, atol=6.e-8)
        np.testing.assert_array_equal(version[[0, -1]], control[[0, -1]])
    assert visited == list(range(9))
    np.testing.assert_array_equal(a, x)
    np.testing.assert_array_equal(b, y)


@pytest.mark.parametrize("damage", ["endpoint", "nan", "frames"])
def test_middle_requires_the_actual_deck_clock(damage):
    rate, (a, b), plan = scene()
    marks = plan["a"]["output_frames"]
    if damage == "endpoint":
        marks[-1] += 1
    elif damage == "nan":
        a[17, 0] = np.nan
    else:
        marks[2] = marks[1]
    with pytest.raises(ValueError):
        next(mid.specimens(a, b, marks, rate))
