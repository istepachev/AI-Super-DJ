"""Known frame locations, reversible motion, missing context and ambiguity."""
import pytest
import numpy as np
from superdj.pulse_sample_search import inspect_samples
from superdj.pulse_spatial import source_fronts


def impulses(rate, meter, offsets=(11,)):
    rng = np.random.default_rng(882)
    ticks = np.rint(rate*(.67+.14*np.arange(4*meter))).astype(int)
    target = int(ticks[3])
    x = rng.normal(0., .000007, (ticks[-1]+round(.45*rate), 2)).astype('float32')
    for j, offset in enumerate(offsets):
        frame = target+round(offset*rate/1000)
        samples = np.arange(round(.018*rate))
        burst = rng.normal(0., .24, len(samples))*np.exp(-samples/(.003*rate))
        burst[0] = .64
        x[frame:frame+len(samples)] += burst[:, None]*([.54, -.67] if j==0 else [-.4, -.52])
    return x, ticks


@pytest.mark.parametrize("rate,meter", [(16000, 3), (48000, 4)])
def test_two_attacks_stay_distinct_during_all_trials(rate, meter):
    x, t = impulses(rate, meter, (-43, 11))
    backup = x.copy()
    expected = [int(t[3])+round(s*rate/1000) for s in (-43, 11)]
    origin = rate+77
    result = inspect_samples(x, t, rate, origin=origin, examine=[3, np.int32(3)])
    assert result["advisory_only"] and result["examined"] == 1
    row, = result["cells"]
    assert row["guide"] == t[3]+origin and row["slot"] == 3
    assert row["competing"] and row["verified"] == 2 and "frame" not in row
    for hit, truth in zip(row["events"], expected, strict=True):
        assert hit["frame"] == truth+origin and hit["assigned"]
        test = hit["challenge"]
        assert test["passed"] and test["exact"]
        assert test["bounds"] == [truth+origin]*2
        steps = {z["samples"] for z in test["checks"] if z["mode"] == "move"}
        assert {-1, 0, 1} <= steps and all(e["passed"] for e in test["checks"])
        assert all(not e["near"] for e in test["checks"] if e["mode"] in ("mute", "core", "other"))
    np.testing.assert_array_equal(backup, x)


@pytest.mark.parametrize("rate,meter", [(16000, 3), (44100, 4), (48000, 4), (96000, 3)])
def test_search_at_every_sample_across_the_old_hop(rate, meter):
    x, t = impulses(rate, meter, (11,))
    truth = int(t[3])+round(.011*rate)
    for displacement in (-1, 0, 1, round(.00025*rate)-1):
        p = source_fronts(x, t+displacement, rate, every_sample=True, mask=np.arange(len(t)) == 3)
        assert p[3]["frame"] == truth
        row, = inspect_samples(x, t+displacement, rate, verify=False, examine=[3])["cells"]
        assert [e["frame"] for e in row["events"]] == [truth]
        assert not row["verified"] and "challenge" not in row["events"][0]


def test_empty_edges_and_bad_requests_do_not_generate_landmarks():
    x, t = impulses(16000, 3, ())
    t -= t[0]
    x.fill(0)
    result = inspect_samples(x, t, 16000, examine=[0, 2, 4])
    assert result["skipped"] == [0, 2] and result["examined"] == 1
    assert result["cells"][0]["events"] == []
    for value in (True, -1, [2., 3], [True], [-1], [len(t)]):
        with pytest.raises(ValueError):
            inspect_samples(x, t, 16000, examine=value)
    with pytest.raises(ValueError):
        inspect_samples(x, t, 16000, verify=1)
    with pytest.raises(ValueError):
        source_fronts(x, t, 16000, every_sample=1)


def test_unavailable_donor_never_wraps_around_the_end():
    x, t = impulses(16000, 3, (-43,))
    start = int(t[3])-round(.343*16000)
    ticks = t[3:7]-start
    result = inspect_samples(x[start:], ticks, 16000, examine=[0])
    row, = result["cells"]
    assert not row["verified"]
    event, = row["events"]
    assert not event["challenge"]["passed"]
    assert any(q["passed"] is None and q["mode"] == "other" for q in event["challenge"]["checks"])
