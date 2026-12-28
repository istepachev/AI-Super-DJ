"""Cross-channel evidence must refer to the arrival, not a carrier cycle."""
import numpy as np
import pytest

from superdj.pulse_cross_power import weak_partial
from superdj.pulse_native_edge import clean_floor, isolated_attack, rise_levels
from superdj.pulse_reconcile import _sweep_time, _action, _coarse


@pytest.mark.parametrize("rate", [16000, 44100, 48000, 96000])
def test_attenuated_partial_requires_unique_lag_and_rise(rate):
    rng = np.random.default_rng(10887)
    t = round(.15*rate)
    s = np.arange(round(.35*rate))/rate
    x = rng.normal(0., .0009, (len(s), 2))
    y = rng.normal(0., .00003, x.shape)
    p = np.arange(round(.061*rate))/rate
    z = (.26*np.sin(2*np.pi*3973*p+1.25)*np.exp(-p/.022))[:, None]*[1., -.47]
    x[t:t+len(p)] += z
    y[t:t+len(p)] += z*.014
    proof = weak_partial(x, y, t, rate)
    assert proof and proof['method'] == "phase_onset"
    assert len({k['window_ms'] for k in proof['matches']}) == 2
    assert all(abs(q['lag'])*1.e6 <= rate*125 for q in proof['matches'])
    for ms in (.0005, .001, .017):
        for sign in (-1, 1):
            shifted = np.roll(y, sign*round(rate*ms), axis=0)
            assert not weak_partial(x, shifted, t, rate)
    held = np.sin(2*np.pi*3973*s)[:, None]*[.21, -.09]
    assert not weak_partial(held, held*.014, t, rate)
    assert not weak_partial(x, np.zeros_like(y), t, rate)
    assert not weak_partial(x, y, t+rate, rate)
    assert not weak_partial(x, y, 0, rate)


def test_separated_ringing_is_not_a_leading_attack():
    rate, t = 48000, 8200
    s = np.arange(15000)/rate
    y = np.sin(2*np.pi*4920*s)[:, None]*[.2, -.09]
    assert not clean_floor(y, t, rate)
    assert not isolated_attack(y, t, rate)
    assert not rise_levels(y, 3, rate)
    assert not clean_floor(y, 5, rate)
    y[:t] = 0.
    assert clean_floor(y, t, rate)
    assert isolated_attack(y, t, rate)
    assert not isolated_attack(np.zeros_like(y), t, rate)


def test_sweep_window_and_physical_attack_must_agree():
    rate, t, origin = 48000, 10400, 4000
    y = np.zeros((30000, 2))
    p = np.arange(3000)/rate
    hit = .22*np.sin(2*np.pi*(56*p+1.2*(1.-np.exp(-p/.012)))+.66)
    hit *= np.minimum(1., (p+1/rate)/.00078)*np.exp(-p/.014)
    y[t:t+len(p)] = hit[:, None]*[.78, -.57]
    event = dict(sweep=dict(offset=150, spread=2), latencies=[0, 0], offset=-95)
    row = dict(reason="sweep", frame=t-150+origin, event=event)
    assert _coarse(row) == 'sweep'
    assert _action(y, row, t, rate, origin) == 'sweep'
    assert _action(y, row, t-160, rate, origin) is None
    rise = _sweep_time(y, [t, t-1, t+1], rate, row, origin)
    assert rise and abs(rise[0]-t) <= 1
    assert _sweep_time(y, [t, t-1, t+1], rate, row, 0) is None
    event['sweep']['spread'] = 48
    assert _sweep_time(y, [t, t-1, t+1], rate, row, origin) is None
    event['chirp_fit'] = {'time': t}
    assert _coarse(row) is None


def test_identical_audio_is_fitted_once_but_clocks_and_changes_are_not():
    from superdj.pulse_spatial import _fit, local_fits

    calls = []

    def measured(block, at, rate, seed):
        calls.append((at, rate, seed))
        return dict(first=int(at)-4, frame=int(at)+3)

    x = np.random.default_rng(42).normal(size=(14000, 2))
    with local_fits():
        first = _fit(measured, x, 5000, 48000, 100)
        first["frame"] = 0
        assert _fit(measured, x[120:], 4880, 48000, 100) == dict(first=4876, frame=4883)
        assert len(calls) == 1
        _fit(measured, x, 5000, 48000, 110)
        _fit(measured, x, 5000, 44100, 100)
        x[5000-round(.055*48000), 0] += 1.e-6
        _fit(measured, x, 5000, 48000, 100)
        assert len(calls) == 4
    _fit(measured, x, 5000, 48000, 100)
    assert len(calls) == 5


def test_decay_is_distinct_from_a_rising_noise_floor():
    rate, t = 48000, 3000
    x = np.random.default_rng(5072).normal(0, .001, size=(5000, 2))
    x[t-864:t-480] *= 1.65
    assert clean_floor(x, t, rate)
    x[t-864:t-96] = x[t-864:t-96][::-1].copy()
    assert not clean_floor(x, t, rate)
