"""Displace the sound without moving the schedule of comparisons."""
import numpy as np
import pytest

from superdj.attack_recurrence import repeated_phase


def passage(rate, meter, lag, seed=719):
    rng = np.random.default_rng(seed)
    q = np.arange(meter+1)*round(rate*.46)+round(rate*.25)
    x = rng.normal(0., .003, (q[-1]+round(rate*.25), 2)).astype("f4")
    half = round(.18*rate)
    common = rng.normal(0., .06, (half*2, 2))
    x[q[0]-half:q[0]+half] += common
    x[q[-1]-half+lag:q[-1]+half+lag] += common
    return x, q


@pytest.mark.parametrize("rate,meter,ms", [
    (16000, 3, -13), (44100, 4, 4), (48000, 4, 0), (96000, 3, 21)])
def test_relative_phase_clock_is_acoustic_and_may_have_no_attack(rate, meter, ms):
    lag = round(ms*rate/1000)
    x, q = passage(rate, meter, lag)
    original = x.copy()
    result = repeated_phase(x, q, rate, beats_per_bar=meter, verify=True, examine=[meter])
    assert np.array_equal(x, original)
    assert result["advisory_only"] and result["verified_controls"]
    link, = result["links"]
    assert link["first"] == 0 and link["second"] == meter
    assert link["status"] == "continuous"
    assert link["guide_gap"] == q[-1]-q[0]
    assert "frame" not in link and link["lag"] == lag
    checks = link["controls"]
    assert checks["passed"] and checks["bounds"] == [lag, lag]
    assert not checks["surrogate_match"] and not checks["reversed_match"]
    assert len(checks["displaced"]) == 8
    for side, delta, offsets in checks["displaced"]:
        assert offsets == [lag+side*delta]*6


def test_a_moved_clock_cannot_change_the_interval_and_windows_do_not_wrap():
    rate = 48000
    x, q = passage(rate, 4, 123)
    q[0] += 73
    q[-1] -= 50
    link, = repeated_phase(x, q, rate, beats_per_bar=4)["links"]
    assert link["lag"] == 246
    assert link["controls"] is None
    assert link["guide_gap"]+link["lag"] == 4*round(.46*rate)+123
    assert repeated_phase(x, q, rate, beats_per_bar=4, examine=[])["examined"] == 0
    q[0] = 0
    assert not repeated_phase(x, q, rate, beats_per_bar=4, examine=[0])["links"]
    with pytest.raises(ValueError):
        repeated_phase(x, q, rate, beats_per_bar=3, verify=1)
    for selected in ([1.5], [False], [-1], [6], 1):
        with pytest.raises(ValueError):
            repeated_phase(x, q, rate, beats_per_bar=4, examine=selected)


def test_periods_impulses_reversed_identical_fragments_and_silence():
    rate = 44100
    x, q = passage(rate, 3, 0)
    carrier = np.sin(np.arange(len(x))*800*2*np.pi/rate)[:, None]*np.ones((1, 2))
    clicks = np.zeros_like(x)
    clicks[q] = 1.
    n = round(.18*rate)
    x[q[-1]-n:q[-1]+n] = x[q[0]-n:q[0]+n][::-1]
    for wave in (x, carrier, np.sign(carrier), clicks, carrier*0):
        assert not repeated_phase(wave, q, rate, beats_per_bar=3, verify=True)["links"]


def test_two_flanks_can_contradict_an_otherwise_strong_centre():
    rate = 48000
    x, q = passage(rate, 3, 22)
    # Copy a shifted lead. The central 32 ms are completely intact.
    lo, hi = round(.16*rate), round(.033*rate)
    x[q[-1]-lo:q[-1]-hi] = x[q[0]-lo-117:q[0]-hi-117]
    links = repeated_phase(x, q, rate, beats_per_bar=3)["links"]
    assert links and links[0]["status"] == "conflict" and links[0]["lag"] is None
