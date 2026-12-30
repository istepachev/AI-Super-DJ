"""An acceleration must preserve the individual samples and all readback votes."""
import numpy as np
import pytest
from scipy.signal import butter, sosfiltfilt

from superdj import attack_readback as rb, onset_filters as filters, onset_route
from superdj.derived_audio import derived_scope


@pytest.mark.parametrize("rate", [32000, 44100, 48000, 88200, 96000, 192000])
@pytest.mark.parametrize("order, cut, kind", [
    (3, 6000., "highpass"), (5, [9800., 14300.], "bandpass"), (4, 180., "lowpass")])
def test_initial_state_and_edges_are_bit_exact(rate, order, cut, kind):
    sos = butter(order, cut, kind, output="sos", fs=rate)
    rng = np.random.default_rng(rate+order)
    x = rng.normal(size=(874, 2))
    x[0, 0], x[-1, 1] = -1., 1.
    for block in (x, x[::-1], x[1::2, ::-1], x.astype(np.float32)):
        expected = sosfiltfilt(sos, block, axis=0)
        actual = filters.filter_stereo(sos.copy(), block)
        assert actual.tobytes() == expected.tobytes()
        assert actual.dtype == expected.dtype


def test_repeated_filter_design_and_in_place_signal_change():
    x = np.zeros((500, 2))
    x[77] = .83, -.51
    sections = butter(4, 550., output="sos", fs=44100)
    first = filters.filter_stereo(sections, x)
    sections[:] = butter(4, 125., output="sos", fs=44100)
    assert not np.array_equal(filters.filter_stereo(sections, x), first)
    with derived_scope(limit_bytes=8*1024**2) as scope:
        old = rb._views(x, 44100)
        assert rb._views(x.copy(), 44100) is old
        x[79] *= .8
        x[78] = -.12, .48
        assert not np.array_equal(rb._views(x, 44100)[1], old[1])
    assert not scope.entries and scope.bytes == 0


def test_short_inputs_preserve_scipy_errors():
    sections = butter(4, 3250., output="sos", fs=44100)
    with pytest.raises(ValueError):
        filters.filter_stereo(sections, np.zeros((8, 2)))


def test_delay_votes_are_independent_of_reuse():
    rng = np.random.default_rng(413)
    rate = 32000
    raw, rival = rng.normal(0., .04, (2, 9000, 2))
    raw[4500:4570] *= 3.
    warped = np.roll(raw, 4, axis=0)
    mix = warped*.6+rival*.5
    row = dict(source=4500, target=4500, status="measured")
    expected = onset_route.follow(raw, warped, rival, mix, row, rate)
    with derived_scope(limit_bytes=0):
        control = onset_route.follow(raw, warped, rival, mix, row, rate)
    assert expected == control
    assert control["isolated"]["stable_range"] == [4, 4]
    assert control["master"]["stable_range"] == [4, 4]
    assert control["transfer"]["stable_range"] == [0, 0]
