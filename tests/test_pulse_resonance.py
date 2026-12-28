"""Lag discrimination and new onsets over stereo tails."""
import numpy as np
import pytest

from superdj.pulse_bass import verify_resonance
from superdj.pulse_masked import recover_masked, _distinct_layer


def simultaneous(rate, *, pitched=True, high=False):
    rng = np.random.default_rng(41109)
    frame = int(.4*rate)
    x = rng.normal(0., .00065, (rate, 2))
    y = rng.normal(0., .0006, x.shape)
    t = np.arange(round(.06*rate))/rate
    before = frame - round(.024*rate)
    if pitched:
        tail = .022*np.sin(2*np.pi*133*t+.74)
    else:
        tail = .038*rng.normal(size=len(t))*np.exp(-t/.028)
    lead = tail[:, None]*[.8, -.4]
    x[before:before+len(t)] += lead
    if not pitched:
        y[before:before+len(t)] += lead
    body = np.sin(2*np.pi*(641*t if high else 125*t-500*t*t)+.22)
    window = np.minimum(1., (t+1/rate)/.0015)*np.exp(-t/.017)
    hit = (.21*body*window)[:, None]*[.4, .9]
    x[frame:frame+len(t)] += hit
    y[frame:frame+len(t)] += hit*[.97, .93]
    return x.astype('float32'), y.astype('float32'), frame


@pytest.mark.parametrize("rate", [44100, 48000, 96000])
@pytest.mark.parametrize("high", [False, True])
def test_resonant_hit_needs_independent_lag_checks(rate, high):
    x, y, t = simultaneous(rate, high=high)
    found = verify_resonance(x, y, t, rate)
    assert len(found) == 2
    lags = []
    for item in found.values():
        shifts = item["lag_samples"]
        assert len(shifts) == 3
        assert max(map(abs, shifts))*1.e6 <= 250*rate
        assert np.ptp(shifts)*1.e6 <= 100*rate
        lags.append(np.median(shifts))
    assert np.ptp(lags)*1.e6 <= 100*rate
    for shift in (.001, -.003, .017):
        n = round(shift*rate)
        assert not verify_resonance(x, np.roll(y, n, 0), t+n, rate)
    assert not verify_resonance(np.zeros_like(x), y, t, rate)
    assert not verify_resonance(x, np.zeros_like(y), t, rate)
    assert not verify_resonance(x[:-1], y, t, rate)


@pytest.mark.parametrize("rate", [44100, 48000, 96000])
def test_second_pan_needs_real_attack_in_both_recordings(rate):
    x, y, t = simultaneous(rate, pitched=False, high=True)
    at = t+round(.00035*rate)
    observed = _distinct_layer(y, at, rate)
    assert observed is not None and abs(observed-t)*1.e6 <= 250*rate
    assert _distinct_layer(np.zeros_like(y), at, rate) is None
    assert _distinct_layer(np.tile(y[:, :1], (1, 2)), at, rate) is None
    rows = [dict(slot=i, guide=t+round((i-1)*rate*.134), reason="unverified", event=None)
            for i in range(4)]
    for bad in (np.zeros_like(x), np.roll(x, round(rate*.003), axis=0)):
        assert recover_masked(bad, y, rows, rate) == rows


def test_early_estimate_is_not_an_anchor():
    x, y, t = simultaneous(48000)
    g = [t-5400, t+50, t+5400, t+10800]
    rows = [dict(guide=k, slot=i, reason="unverified", event=None) for i, k in enumerate(g)]
    for reason in ("verified_ramp", "paired_edge"):
        rows[1].update(reason=reason, frame=t-120, event=dict(method=reason, offset=-170))
        result = recover_masked(x, y, rows, 48000)
        assert abs(result[1]['frame']-t) <= 12
        assert result[1]['event']['prior_frame'] == t-120
        for key in ("locked", "manual", "clipped"):
            protected = [rows[0], dict(rows[1], **{key: True}), *rows[2:]]
            assert recover_masked(x, y, protected, 48000) == protected
