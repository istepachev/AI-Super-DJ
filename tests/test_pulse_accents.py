import numpy as np
import pytest

from superdj.pulse_accents import accent_profile


def profile(x, q, meter=3):
    return accent_profile(x, 16000, q, beats_per_bar=meter)


def bed():
    q = np.rint(16000*np.cumsum([.3, .45, .44, .42, .41, .40, .40])).astype(int)
    return np.zeros((q[-1]+4800, 2), dtype="float32"), q


def burst(x, at, hz):
    t = np.arange(600)/16000
    tone = .65*np.sin(2*np.pi*hz*t)*np.exp(-45*t)
    x[at:at+len(t)] += np.column_stack((tone, -tone))


@pytest.mark.parametrize("meter", [3, 4])
def test_positions_and_stereo_energy(meter):
    x, q = bed()
    wanted = [(0, 0, 74, 0), (1, 1, 740, 2), (2, 2, 2200, 3), (3, 3, 6100, 4)]
    for beat, div, f, band in wanted:
        burst(x, q[beat]+round((q[beat+1]-q[beat])*div/4), f)
    copy = x.copy()
    report = profile(x, q, meter)
    assert report["advisory_only"] and len(report["cells"]) == 24
    for beat, div, f, band in wanted:
        c = report["cells"][4*beat+div]
        assert c["position"] == beat % meter + 1
        assert c["subdivision"] == div and c["stronger"][band]
        assert not {"frame", "event", "passed"} & c.keys()
    assert not any(report["cells"][-1]["stronger"])
    np.testing.assert_array_equal(x, copy)


def test_missing_context_silence_and_sustained_tone():
    x, q = bed()
    report = profile(x[q[0]:], q-q[0])
    assert report["cells"][0]["contrast"] is None
    assert report["cells"][1]["control_count"] == 3
    assert report["cells"][4]["control_count"] == 4
    assert report["cells"][0]["stronger"] is None
    assert all(not any(c["stronger"]) for c in report["cells"][1:])
    x[:, 0] = .25*np.cos(np.arange(len(x))*2*np.pi*81/16000)
    assert not any(c["stronger"][0] for c in profile(x, q)["cells"])


def test_do_not_call_off_grid_changes_on_the_beat():
    x, q = bed()
    for i, n in zip(q, np.diff(q)):
        for p in (1, 3, 5, 7):
            burst(x, i+round(p*n/8), 5100)
    assert all(not c["stronger"][4] for c in profile(x, q)["cells"])


@pytest.mark.parametrize("bad", [2, True, 4.0, 5])
def test_invalid_meter(bad):
    with pytest.raises(ValueError):
        profile(*bed(), bad)


def test_invalid_clock_or_audio():
    x, q = bed()
    for bad in (q[::-1], q.astype(float), q[:1], q+5000, np.array([3, 43])):
        with pytest.raises(ValueError):
            profile(x, bad)
    with pytest.raises(ValueError):
        profile(x[:, 0], q)
    x[17, 0] = np.nan
    with pytest.raises(ValueError):
        profile(x, q)
