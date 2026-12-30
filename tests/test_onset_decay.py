"""Known timing and ambiguity controls, separate from recorded background trials."""
from copy import deepcopy

import numpy as np
import pytest

from superdj import onset_decay as decay


def ringing(rate=48000, at=None, width=None, hz=870., release=.014, rise=.00022,
            direction=(.85, -.6), noise=.001, seed=773, bend=0., phase=.35):
    at = round(.14*rate) if at is None else at
    width = round(.12*rate) if width is None else width
    rng = np.random.default_rng(seed)
    pcm = rng.normal(0., noise, (round(.28*rate), 2))
    t = np.arange(len(pcm)-at)/rate
    env = .26*np.exp(-t/release)*np.minimum(1., (t+1./rate)/max(1./rate, rise))
    wave = env*np.sin(2*np.pi*(hz*t+.5*bend*t*t)+phase)
    pcm[at:] += wave[:, None]*direction
    return pcm.astype("float32"), at, width


@pytest.mark.parametrize("rate", [32000, 44100, 48000, 88200, 96000])
def test_two_fits_pin_the_same_sample_even_with_no_prior(rate):
    x, t, w = ringing(rate, rise=.0012)
    result = decay.decay_contact(x, t-round(.0069*rate), w, None, rate)
    assert result["frame"] == t and result["advisory_only"] is True
    assert len(result["scans"]) == 2 and len(result["trials"]) == 18
    assert all(abs(n-t)*4000 <= rate for n in result["trials"])
    assert all(len(s["views"]) == 3 for s in result["scans"])
    assert len(result["levels"]) == 2


@pytest.mark.parametrize("hz,bend", [(120., -760.), (80., 290.), (1070., 0.)])
def test_moving_audio_moves_the_clock_but_moving_the_guide_does_not(hz, bend):
    x, t, w = ringing(hz=hz, bend=bend, rise=.0004)
    for dx, shift in ((0, -24), (0, 24), (-816, 0), (816, 0)):
        shifted = np.roll(x, dx, axis=0)
        record = decay.decay_contact(shifted, t+shift, w, t+332, 48000)
        assert record and abs(record["frame"]-t-dx) <= 1


@pytest.mark.parametrize("why", ["silence", "clip", "invalid", "sustained",
                                    "rival", "known", "short", "edge", "outside"])
def test_do_not_call_a_level_change_an_onset(why):
    x, t, w = ringing(release=10. if why == "sustained" else .014)
    prior = None
    if why == "silence":
        x[:] = 0.
    if why == "clip":
        x[t-50, 0] = 1.
    if why == "invalid":
        x[t, 1] = np.nan
    if why == "rival":
        # Equal-strength short pulses in different directions, both in this cell.
        x = ringing(at=t-1536, release=.008)[0]
        x += ringing(at=t+1536, direction=(.65, .86), release=.008, seed=3)[0]
    if why == "known":
        prior = t
    if why == "outside":
        prior = t+w//2
    if why == "short":
        w = 17
    if why == "edge":
        t = w//2
    assert decay.decay_contact(x, t, w, prior, 48000) is None


def test_second_lattice_cannot_disagree_even_by_one_sample_beyond_250us(monkeypatch):
    x, t, w = ringing()
    fixed = dict(trials=[t]*9, seed=dict(axis=0.))
    other = deepcopy(fixed)
    other["trials"][4] += 13
    answers = iter([fixed, other])
    monkeypatch.setattr(decay, "_locate", lambda *args: next(answers))
    assert decay.decay_contact(x, t, w, None, 48000) is None


def test_missing_or_unscaled_pcm_cannot_establish_a_new_contact():
    x, t, w = ringing()
    for signal in (None, x[:, 0], np.int16(x*20000), x[:, :1]):
        assert decay.decay_contact(signal, t, w, None, 48000) is None
