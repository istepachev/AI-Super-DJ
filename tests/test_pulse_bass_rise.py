"""An observed change in slope is evidence for an end, never a guide time."""
import numpy as np
import pytest

from superdj import pulse_bass_rise, pulse_corners, pulse_spectral


def _scene(rate, duration, seed=7):
    n = round(.22*rate)
    t = np.arange(n)/rate
    p = round(rate*.116)
    age = np.arange(n)-p
    count = round(rate*duration)
    v = np.maximum(age/rate, 0)
    angle = 2*np.pi*(62*v+80*.015*(1.-np.exp(-v/.015)))+.48
    env = np.clip((age+1)/count, 0., 1.)*np.exp(-v/.021)
    foundation = .002*np.sin(2*np.pi*t*230.)[:, None]
    bed = foundation + np.random.default_rng(seed).normal(0, .00001, (n, 2))
    hit = (np.sin(angle)*env)[:, None]*[.21,.17]
    return bed+hit, .15*bed+hit, p, p+count


@pytest.mark.parametrize("rate", [44100, 48000])
@pytest.mark.parametrize("rise", [.00115, .00183, .00227])
def test_free_and_constrained_fits_return_start(rate, rise):
    x, _, start, end = _scene(rate, rise)
    original = x.copy()
    for delta in [-.00024,.0004]:
        centre = start+round(delta*rate)
        fixed = pulse_spectral.stereo_fit(x, centre, rate, slope_end=end)
        assert abs(fixed["frame"]-start)*1.e6 <= 125*rate
        assert abs(fixed["rise_ms"]-rise*1000.) < .14
        assert np.isfinite(fixed["sensitivity_us"])
    np.testing.assert_array_equal(x, original)


def test_supported_ramp_and_wrong_timebase():
    rate = 48000
    x, y, start, end = _scene(rate, .00131)
    estimate = start+21
    fit = dict(frame=estimate, rise_ms=(end-estimate)/48.,
               sensitivity_us=33, residual=.11)
    result = pulse_bass_rise._estimate(x, y, estimate, rate, fit)
    assert result and abs(result[0]-start) <= 6
    for shift in (-816, -17, 17, 816):
        assert not pulse_bass_rise._estimate(x, np.roll(y, shift, axis=0), estimate, rate, fit)
    assert not pulse_bass_rise._estimate(x, y, 0, rate, fit)
    assert not pulse_bass_rise._estimate(x, y, estimate, rate, dict(fit, sensitivity_us=3))


def test_short_edge_needs_independent_layer():
    rate = 48000
    x, y, start, _ = _scene(rate, .00002)
    result = pulse_corners._isolated(x, y, start-25, rate)
    assert result and abs(result[0]-start) <= 6
    for shift in (-816, -17, 17, 816):
        assert pulse_corners._isolated(x, np.roll(y, shift, axis=0), start-25, rate) is None


def test_cannot_relabel_locked_or_disputed_strokes():
    row = dict(reason="multiband", event={}, frame=3050, guide=3000)
    p = dict(slot=0, frame=3030, source_method="spectrum", action="refinement")
    raw = [dict(reason="spectrum", frame=3030)]
    for label in ("locked","manual","clipped","close_pair","chirp_fit"):
        for record in (dict(row, **{label:True}), dict(row, event={label:True})):
            assert pulse_bass_rise.refine(None,None,[3000],48000,0,[record],raw,[p]) == [p]
            assert pulse_corners.refine_short(None,None,[3000],48000,0,[record],raw,[p]) == [p]


def test_an_end_constraint_cannot_repeat_an_old_extrapolation(monkeypatch):
    x, y, start, end = _scene(48000, .00131)
    model = dict(frame=start-19, rise_ms=1.5, residual=.85, sensitivity_us=85.)
    monkeypatch.setattr(pulse_bass_rise, "_tone", lambda *args: (130., None))
    monkeypatch.setattr(pulse_bass_rise, "_change", lambda *args: [dict(frame=end)])
    monkeypatch.setattr(pulse_bass_rise, "stereo_fit", lambda *args, **kwargs: model)
    monkeypatch.setattr(pulse_bass_rise, "_guard", lambda *args: pytest.fail("unstable fit reached approval"))
    assert not pulse_bass_rise._estimate(x, y, start, 48000, model)
    clean = dict(model, frame=start, residual=.2, sensitivity_us=11.)
    assert not pulse_bass_rise._estimate(x, y, start, 48000, clean)
