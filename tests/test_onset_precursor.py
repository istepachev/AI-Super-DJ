"""Sub-millisecond precursors, competing attacks and physical offsets."""
import numpy as np
import pytest

from superdj.onset_precursor import burst_jump


def _test_scene(rate, seed, kind="rising", direction=(.7, .7)):
    p = int(rate*.1)
    n = 2*p
    at = p+round(.00057*rate)
    rng = np.random.default_rng(seed)
    x = rng.normal(0., .001, (n, 2))
    t = (np.arange(n)-p)/rate
    direction = np.asarray(direction)
    u = rng.normal(size=n)
    if kind in ("rising", "click", "tone", "double", "short", "late"):
        a = np.clip(.008+.006*t/.0005, 0., .009)
        x += (a*u)[:, None]*direction
    if kind == "two":
        x[p:] += (.021*u[p:])[:, None]*direction
    y = rng.normal(size=n-at)
    if kind in ("double", "short", "late"):
        pos = p+(round(.00016*rate) if kind == "late" else 0)
        x[pos] += .050*direction
        if kind != "short":
            x[pos:] += (.021*u[pos:])[:, None]*direction
    if kind in ("rising", "double", "short", "late"):
        y[0] = 2.
    if kind == "tone":
        y = np.cos(2*np.pi*144*t[:n-at])
    if kind == "click":
        y[1:] = 0.
    if kind != "empty":
        x[at:] += (.17*y)[:, None]*direction
    return x, at, p



@pytest.mark.parametrize("rate, seed", [(32000, 13), (44100, 58), (48000, 21),
                                       (88200, 19), (96000, 215)])
def test_continuous_rising_bed_with_one_sharp_burst(rate, seed):
    audio, event, prior = _test_scene(rate, seed)
    mark = burst_jump(audio, prior, round(rate*.112), prior, rate)
    assert mark["advisory_only"] and mark["method"] == "burst_jump"
    assert len(mark["trials"]) == 27 and len(mark["views"]) == 9
    assert max(abs(p-event) for p in mark["trials"])*8000 <= rate
    assert abs(mark["frame"]-event) <= 1
    for shift in (-round(rate*.017), round(rate*.017)):
        moved = np.roll(audio[:, ::-1], shift, axis=0)
        new = burst_jump(moved, prior, round(rate*.112), prior+shift, rate)
        assert new["frame"] == mark["frame"]+shift
        assert burst_jump(moved, prior, round(rate*.112), prior, rate) is None


@pytest.mark.parametrize("kind", ["two", "double", "short", "late", "click", "tone", "empty"])
def test_do_not_skip_a_first_hit_or_promote_an_isolated_peak(kind):
    for rate, seed in ((32000, 248), (32000, 415), (48000, 21), (96000, 215)):
        source, _, prior = _test_scene(rate, seed, kind)
        assert burst_jump(source, prior, round(rate*.112), prior, rate) is None


def test_bad_clocks_edges_and_clipping():
    source, _, prior = _test_scene(48000, 21)
    for old in (None, 0, len(source)-1, prior+2600):
        assert burst_jump(source, prior, 5100, old, 48000) is None
    for wrong in (source[:, 0], np.array(1), source[:, :1], source*0):
        assert burst_jump(wrong, prior, 5100, prior, 48000) is None
    for value in (1., -1., np.nan, np.inf):
        source[prior-9, 0] = value
        assert burst_jump(source, prior, 5100, prior, 48000) is None
