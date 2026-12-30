"""A preflight envelope must be reproducible without the delivered master."""
from copy import deepcopy

import numpy as np
import pytest
import soundfile as sf

from superdj import onset_envelope as model
from superdj.difficult_mix import voice_gains
from tools import review_blend_probe as cli
from tools.review_deck_transport import pcm_id


def tracks(rate, seconds):
    n = round(rate*seconds)
    return np.random.default_rng(411).normal(0., .045, size=(2, n, 2)).astype("float32")


@pytest.mark.parametrize("rate", (32000, 44100, 48000, 88200))
def test_release_clocks_are_independent_of_track_ids_and_notes(rate):
    a, b = tracks(rate, 1)
    va, vb = .43*a, .33*b
    va[int(.91*rate):] = 0
    vb[:int(.09*rate)] = 0
    # Weak spill is not a second sustained lead. Strengthen both tracks
    # without changing their relative levels or where the phrases end.
    assert model._exchange(a, b, va, vb, rate, 8) is None
    a, b, va, vb = (z*2.5 for z in (a, b, va, vb))
    proof = model._exchange(a, b, va, vb, rate, 8)
    assert proof["sample_rate"] == rate
    g, h = voice_gains(len(a), rate, proof)
    assert g[0, 0] == 1 and g[-1, 0] == 0
    assert h[0, 0] <= .00011 and h[-1, 0] == 1
    assert np.all(np.diff(g[:, 0]) <= 0.) and np.all(np.diff(h[:, 0]) >= 0.)
    assert model._exchange(a, b, va, vb*0., rate, 8) is None
    assert model._exchange(a[:-1], b[:-1], va[:-1], vb[:-1], rate, 8) is None


def test_sustained_activity_suppresses_retention_when_voices_overlap():
    rate = 32000
    a, b = tracks(rate, 4)
    output = list(range(0, len(a)+1, 4000))
    sources = (a.copy(), b.copy())
    plain, proof = model.predict(a, b, output, rate, voices=(.6*a, .6*b), retention=0.)
    other, compare = model.predict(a, b, output, rate, voices=(.6*a, .6*b), retention=.82)
    assert proof["exchange"] and proof["retention"] == 0. and proof["taper"] is None
    assert not proof["mastered"] and not proof["cleared"]
    assert compare == proof and np.array_equal(plain, other)
    assert all(np.array_equal(v, w) for v, w in zip(sources, (a, b)))
    assert np.allclose(plain[[0, -1]], [a[0], b[-1]], atol=.000025, rtol=0.)
    assert 0. <= proof["gain_db"] <= 2.8
    for bad in (True, 1.01, np.inf, np.nan, -1):
        with pytest.raises(ValueError):
            model.predict(a, b, output, rate, voices=(.6*a, .6*b), retention=bad)


def test_gain_is_bounded_and_cannot_turn_a_breakdown_into_an_attack():
    rate = 44100
    a, b = tracks(rate, 4)
    z = np.zeros_like(a)
    for x, y, proxy in [(a, b, a*3), (z, z, z), (z[:32], z[:32], z[:32])]:
        corrected, db = model._level(proxy, x, y, rate)
        assert not db and np.array_equal(proxy, corrected)
    quiet = .1*a
    quiet[rate*2:rate*3] = 0.
    corrected, db = model._level(quiet, a, b, rate)
    assert db == 2.8
    assert np.array_equal(quiet[[0, -1]], corrected[[0, -1]])
    assert not np.any(corrected[rate*2:rate*3])
    assert np.allclose(quiet[rate*3//2]*10**(.05*db), corrected[rate*3//2])


def test_cli_compares_symmetric_foreground_and_both_dry_shifts(tmp_path):
    rate = 32000
    a, b = tracks(rate, 4)
    frames = list(range(0, len(a)+1, 4000))
    files = {}
    first = dict(schema="dry-pair-clock-v1", rate=rate)
    for s, signal in zip("ab", (a, b)):
        key = pcm_id(signal)
        first[s] = dict(source_pcm=key, deck_pcm=key,
                        cells=[[f, "drums", 0, 0] if i == 12 else [f, "unconfirmed", None, 0]
                               for i, f in enumerate(frames[:-1])],
                        source_frames=frames, output_frames=frames, pins=[])
        files[s] = [tmp_path/f"{s}-{i}.wav" for i in range(3)]
    last = deepcopy(first)
    for s, signal in zip("ab", (a, b)):
        changed = np.roll(signal, 120, axis=0) if s == "a" else signal
        for path, arr in zip(files[s], (signal, signal, changed)):
            sf.write(path, arr, rate, subtype="FLOAT")
        last[s]["deck_pcm"] = pcm_id(changed)
    voices = tuple([files[s][i] for s in "ab"] for i in (1, 2))
    args = dict(voices=voices, envelope=True, required={"a": [12], "b": []})
    answer = cli.compare(first, last, files, **args)
    assert answer["before"]["exchange"] and answer["after"]["exchange"]
    assert not answer["cleared"] and not answer["master_checked"]
    assert any(item["link"] == "a.isolated" and item["slot"] == 12 for item in answer["concerns"])
    with pytest.raises(ValueError, match="separately"):
        cli.compare(first, last, files, middle_step=4, **args)
