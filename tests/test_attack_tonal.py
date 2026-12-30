import numpy as np
from superdj.attack_tonal import tonal_rise
from superdj.attack_review import _counts
import pytest


def attack(rate, freq=4193., rise=.00065, polarity=1, moment=.16):
    rng = np.random.default_rng(8140)
    centre = round(rate*.14)
    n = round(rate*.31)
    t = np.arange(n)/rate
    x = rng.normal(0, .0013, (n,2)) + .065 * np.sin(2*np.pi*87*t[:,None])*[.5,.9]
    front = round(rate*moment)
    u = t[:n-front]
    amp = np.minimum(1, (u+1/rate)/max(1/rate,rise))
    wave = .22*amp*np.sin(2*np.pi*freq*u+.47)*np.exp(-u/.014)
    x[front:] += wave[:,None]*[.63,.88*polarity]
    return x.astype('float32'), centre, front, round(.045*rate)


@pytest.mark.parametrize("rate", [16000, 22050, 32000, 44100, 48000, 88200, 96000, 192000])
@pytest.mark.parametrize("rise", [0., .0004, .0015])
def test_free_rise_is_not_quantized_to_the_spectral_hop(rate, rise):
    x, centre, t, radius = attack(rate, rise=rise, polarity=-1)
    before = x.copy()
    hit = tonal_rise(x, centre, radius, rate)
    assert hit["method"] == "tonal_rise"
    assert hit["frame"] == hit["trials"][0]
    assert all(abs(n-t) <= 1 for n in hit["trials"])
    assert np.array_equal(x, before)
    # A supported earlier choice inside the timing radius is left intact.
    assert tonal_rise(x, centre, radius, rate, prior=t) is None


def test_independent_starts_require_complete_evidence():
    x, centre, at, radius = attack(48000, moment=.131)
    runs = [tonal_rise(x, centre+d, radius, 48000) for d in (0,-24,24)]
    assert all(abs(q["frame"]-at) <= 1 for q in runs)
    record = dict(proposal=runs[0], tone_rechecks=runs[1:],
                  source_rechecks=[n for run in runs[1:] for n in run["trials"]])
    assert _counts(record) == [len(v["views"]) for v in runs]
    record["tone_rechecks"][1]["views"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        _counts(record)


def test_no_clock_from_silence_a_continuous_note_or_equally_strong_rivals():
    rate = 48000
    x, g, t, radius = attack(rate)
    assert tonal_rise(np.zeros_like(x), g, radius, rate) is None
    t0 = np.arange(len(x))/rate
    sustained = np.sin(2*np.pi*4352*t0)[:,None]*np.ones((1,2))
    assert tonal_rise(sustained, g, radius, rate) is None
    y, *_ = attack(rate, freq=7234., moment=.112)
    assert tonal_rise(x+y, g, radius, rate) is None
    assert tonal_rise(x[:t+8], g, radius, rate) is None
