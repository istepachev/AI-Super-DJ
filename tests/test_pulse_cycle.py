"""A relative phase, when present, is never a measured drum attack."""
import numpy as np
import pytest

from superdj.pulse_cycle import texture_phase


def _signal(rate, meter):
    rng = np.random.default_rng(8613)
    ticks = np.arange(meter*3)*int(.40*rate)+int(.3*rate)
    x = rng.normal(0., .005, (ticks[-1]+int(.2*rate), 2))
    h = int(rate*.16)
    sound = rng.normal(0., .008, (2*h, 2))
    for j, delta in ((0,0), (meter,round(rate*.009)), (2*meter,0)):
        k = ticks[j]+delta
        x[k-h:k+h] += sound
    return x,ticks


@pytest.mark.parametrize("meter", [3, 4])
@pytest.mark.parametrize("rate", [16000, 44100, 48000])
def test_phase_recognizes_displaced_fragment_not_grid(rate,meter):
    x,ticks = _signal(rate,meter)
    result = texture_phase(x,ticks,rate,beats_per_bar=meter,examine=[0,1])
    first,quiet = result["positions"]
    assert not quiet["matches"]
    assert len(first["matches"]) == 2
    a,b = first["matches"]
    assert a["lag_samples"] == [round(rate*.009)]*3
    assert b["lag_samples"] == [0]*3
    assert a["reference"] == meter and b["reference"] == 2*meter
    assert not {"frame","event","approved"} & set(first)
    assert not {"frame","event","approved"} & set(a)


def test_one_side_repeat_periodic_signal_and_silence_do_not_vote():
    rate = 48000
    x,ticks = _signal(rate,4)
    for k in (4,8):
        x[ticks[k]+round(rate*.005):ticks[k]+round(rate*.18)] = 0
    cases = [x, np.zeros_like(x), np.sin(np.arange(len(x))*.47)[:,None]*np.ones((1,2))]
    for signal in cases:
        out = texture_phase(signal,ticks,rate,beats_per_bar=4,examine=[0])
        assert not out["positions"][0]["matches"]


def test_invalid_requests_and_missing_margin():
    x,ticks = _signal(48000,4)
    for g in (ticks[::-1], ticks.astype(float), [-1], [], [0,200]):
        with pytest.raises(ValueError):
            texture_phase(x,g,48000,beats_per_bar=4)
    for opts in (dict(beats_per_bar=5),dict(beats_per_bar=3, examine=[11,12])):
        with pytest.raises(ValueError):
            texture_phase(x,ticks,48000,**opts)
    out = texture_phase(x,ticks-ticks[0],48000,beats_per_bar=4,examine=[0])
    assert out["positions"] == [dict(beat=0,matches=[])]
