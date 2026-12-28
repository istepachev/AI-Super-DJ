"""Short recurring stereo fronts are useful evidence, never automatic drum labels."""
import json

import numpy as np
import pytest

from superdj.pulse_clicks import inspect_sharp


def _clicks(meter, rate, count=7, negative=False):
    rng = np.random.default_rng(rate+meter)
    ticks = np.arange(4*meter*8)*(rate//8)+rate//3
    x = rng.normal(0, .0009, size=(ticks[-1]+rate//3, 2)).astype(np.float32)
    expected = {}
    for bar in range(count):
        for div in range(4):
            i = bar*4*meter+div
            at = int(ticks[i])+round(rate*.005)+bar%3
            # Repeated discontinuity followed by an unrelated background.
            x[at:at+rate//250] += np.array([.22, -.125])*(-1 if negative and bar==0 else 1)
            expected[i] = at
    return x, ticks, expected


@pytest.mark.parametrize("meter,rate", [(3, 44100), (4, 48000)])
def test_cross_bar_sharp_is_independent_of_grid_and_crop(meter, rate):
    x, g, expected = _clicks(meter, rate)
    def measured(start, offset):
        data = inspect_sharp(x[start:], g-start+offset, rate, origin=start, beats_per_bar=meter)
        assert data["status"] == "measured"
        assert json.loads(json.dumps(data, allow_nan=False)) == data
        seen = set()
        for row in data["cells"]:
            i = row["slot"]
            assert row["guide"] == g[i]+offset
            assert row["subdivision"] == i%4
            assert row["bar"] == 1+i//(4*meter)
            assert row["evidence"] == "repeated_stereo_edge" and "drum" not in row
            assert len({k//(4*meter) for k in row["peer_slots"]}) >= 3
            assert i//(4*meter) not in {k//(4*meter) for k in row["peer_slots"]}
            assert len(row["measurements"]) == 12 and row["spread_samples"] == 0
            seen.add((i, row["slope_start"]))
        return seen
    # Both the leading and the opposite discontinuity are sharp. Keep both.
    edges = {(i, t+delta) for i, t in expected.items() for delta in (0, rate//250)}
    assert measured(0, 0) == measured(817, -99) == edges


def test_reject_inverted_unrelated_or_too_few_bars():
    for count, negative in ((3, False), (4, True)):
        x, g, _ = _clicks(4, 48000, count=count, negative=negative)
        assert not inspect_sharp(x, g, 48000)["cells"]
    tone = np.sin(np.arange(len(x))*2*np.pi*440/48000)
    assert not inspect_sharp(np.stack([tone, tone], axis=1), g, 48000)["cells"]
    x[:] = 0.
    assert not inspect_sharp(x, g, 48000)["cells"]


def test_reject_short_padding_and_unsupported_clocks():
    x, g, _ = _clicks(4, 48000)
    assert inspect_sharp(x, g-g[0], 48000)["status"] == "insufficient_margins"
    for patch in (dict(origin=-1), dict(origin=True), dict(beats_per_bar=2)):
        with pytest.raises(ValueError):
            inspect_sharp(x, g, 48000, **patch)
    with pytest.raises(ValueError):
        inspect_sharp(x, g+.1, 48000)
