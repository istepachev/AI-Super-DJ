import json

import numpy as np
import pytest

from superdj.attack_margin import review_margin
from superdj.source_deck_fronts import measure_deck_fronts
from tools.review_deck_transport import pcm_id, verify


def _attack(rate=44100):
    """Quiet bed, weak leading detail and an isolated sharp rise."""
    t = round(.3*rate)
    wave = np.zeros((2*t, 2), dtype="f4")
    phase = round(.01032*rate)
    dt = round(.00175*rate)
    p = t+phase
    rng = np.random.default_rng(18)
    noise = (.06*rng.normal(size=(round(.009*rate), 2))).astype("f4")
    noise[0] = [.22, -.28]
    n = round(.00073*rate)
    wave[:] = .00035*rng.normal(size=wave.shape)
    wave[p-n:p] = .0015*rng.normal(size=(n, 2))
    wave[p:p+len(noise)] = noise
    other = np.roll(wave, -dt, axis=0)
    anchors = [t-round(.125*rate), t, t+round(.125*rate)]
    return wave, other, anchors, phase


def test_recentered_probe_preserves_phase_and_leaves_the_narrow_reading_empty():
    x, y, v, phase = _attack()
    r = 44100
    clock = dict(schema="interior-clock-v1", source_pcm=pcm_id(x), deck_pcm=pcm_id(y),
                 rate=r, source_frames=v, deck_frames=v, groups=[dict(index=1, marks=[phase])],
                 protected=[0, 2])
    z, report = verify(x, y, r, clock, method="margin")
    json.dumps(report, allow_nan=False)
    assert not report["refused"] and not report["cleared"] and report["candidate_only"]
    original = report["original"][1]
    assert original["offset"] == phase-round(.00175*r)
    assert report["original_clock_after"] == measure_deck_fronts(x, z, v, v, r)
    assert report["original_clock_after"][1]["offset"] is None
    mark, = report["transferred"]
    assert mark["phase"] == phase and not mark["ordinary_observation"]
    assert len(mark["after"]) == len(mark["witnesses"]) == 3
    assert {q["observed"] for q in mark["after"]} == {v[1]+phase}
    assert {q["absolute_frame"] for q in mark["witnesses"]} == {v[1]+phase}
    assert {q["observed"] for q in mark["witnesses"]} == {v[1]+original["offset"]}
    assert np.array_equal(x[v[1]-220:v[1]+phase+220], z[v[1]-220:v[1]+phase+220])
    for i in [0, 2]:
        assert np.array_equal(z[v[i]-1455:v[i]+1455], y[v[i]-1455:v[i]+1455])
    assert pcm_id(x) == clock["source_pcm"] and pcm_id(y) == clock["deck_pcm"]


@pytest.mark.parametrize("rate", [32000, 44100, 48000, 96000])
def test_unrelated_or_protected_events_are_never_reclassified(rate):
    x, y, v, p = _attack(rate)
    for marks, protect in [([p], [1]), ([p, 0], []), ([0], [])]:
        z, proof = review_margin(x, y, v, v, rate, {1: marks}, protected=protect)
        assert z is y and proof["refused"] and not proof["transferred"]
    with pytest.raises(ValueError):
        review_margin(x, y, v, v, rate, {1: [p], 2: [p]})


def test_wrong_or_absent_deck_attack_does_not_authorize_an_edit():
    x, y, v, p = _attack()
    for other in (np.zeros_like(y), -y, np.roll(y, 1120, axis=0)):
        z, proof = review_margin(x, other, v, v, 44100, {1: [p]})
        assert z is other and proof["refused"] and not proof["transferred"]
