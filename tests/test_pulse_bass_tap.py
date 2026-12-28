import json

import numpy as np
import pytest
from scipy.signal import butter, sosfiltfilt

from superdj.pulse_bass_tap import bass_taps


def pulses(rate=48000, meter=4, part=0, bars=8, offset=0, variant=None):
    ticks = np.rint(rate * (.4 + np.arange(bars * meter * 4) * .1123)).astype(int)
    target = meter * 4 * (bars // 2) + part
    wave = np.zeros((ticks[-1] + round(.4*rate), 2), dtype="f4")
    t = np.arange(round(.16*rate)) / rate
    pulse = .38*np.sin(2*np.pi*(116*t-155*t*t))*np.exp(-22*t)
    snap = .33*np.cos(2*np.pi*4350*t)*np.exp(-1270*t)
    raw = pulse + snap
    high = sosfiltfilt(butter(5, 1600, btype="highpass", fs=rate, output="sos"),
                        np.pad(raw, round(.03*rate)))
    time = None
    for ix, slot in enumerate(range(part, len(ticks), 4*meter)):
        at = ticks[slot] + round(.004*rate)
        scale = .43 + ix*.06
        if slot == target:
            time = int(at) + offset
            if variant == "empty":
                continue
            if variant in ("tap", "bass", "split"):
                base = at-round(.03*rate)
                low = np.pad(raw, round(.03*rate)) - high
                if variant != "tap":
                    wave[base:base+len(low)] += low[:, None]*scale
                if variant != "bass":
                    wave[base+offset:base+offset+len(high)] += high[:, None]*scale
                continue
            at += offset
        wave[at:at+len(raw)] += raw[:, None]*scale
    return wave, ticks, target, time


@pytest.mark.parametrize("rate,meter", [(16000, 3), (44100, 4), (48000, 3), (96000, 4)])
@pytest.mark.parametrize("part", range(4))
def test_time_is_independent_of_guide(rate, meter, part):
    delta = round(rate * (-.017 if part % 2 else .0091))
    wave, ticks, k, time = pulses(rate, meter, part, offset=delta)
    before = wave.copy()
    result = bass_taps(wave, ticks, rate, beats_per_bar=meter, origin=805, examine=[k])
    assert result["advisory_only"] and result["examined"] == 1
    row, = json.loads(json.dumps(result, allow_nan=False))["cells"]
    assert row["slot"] == k
    assert row["guide"] == ticks[k]+805
    assert row["frame"] == time+805
    assert row["corroborating_frames"] == [time+805]*2
    bars = [v//(meter*4) for v in row["peer_slots"]]
    assert len(set(bars)) == len(bars) >= 3
    assert k//(meter*4) not in bars
    assert np.array_equal(before, wave)


@pytest.mark.parametrize("variant,offset", [
    ("empty", 0), ("tap", 0), ("bass", 0), ("split", -24), ("split", 24),
    ("split", 816), ("split", -816), ("split", -133), ("split", 74)])
def test_bass_alone_or_a_split_tap_are_not_joint_evidence(variant, offset):
    wave, ticks, k, _ = pulses(offset=offset, variant=variant)
    assert not bass_taps(wave, ticks, 48000, beats_per_bar=4, examine=[k])["cells"]


def test_inadequate_peers_silence_and_short_margins():
    src, ticks, k, _ = pulses(bars=3)
    assert not bass_taps(src, ticks, 48000, beats_per_bar=4)["cells"]
    src, ticks, k, _ = pulses()
    assert not bass_taps(src*0, ticks, 48000, beats_per_bar=4)["cells"]
    shift = ticks[0]-2000
    assert not bass_taps(src[shift:], ticks-shift, 48000, beats_per_bar=4, examine=[0])["cells"]


@pytest.mark.parametrize("args", [dict(origin=-1), dict(origin=False), dict(examine=[2.5]),
    dict(examine=True), dict(examine=[-1]), dict(examine=[128]), dict(beats_per_bar=2),
    dict(beats_per_bar=3.0)])
def test_invalid_clock_is_rejected(args):
    src, ticks, k, _ = pulses()
    with pytest.raises(ValueError):
        bass_taps(src, ticks, 48000, **dict({"beats_per_bar": 4}, **args))


@pytest.mark.parametrize("rate,meter", [(16000, 3), (44100, 4), (48000, 4), (96000, 3)])
@pytest.mark.parametrize("change", ["full", "tap", "bass", "split", "empty"])
def test_bass_is_independent_of_missing_or_moved_highs(rate, meter, change):
    delta = round(-.017 * rate)
    wave, ticks, k, _ = pulses(rate, meter, 1, offset=delta, variant=change)
    old = bass_taps(wave, ticks, rate, beats_per_bar=meter, examine=[k])
    new = bass_taps(wave, ticks, rate, beats_per_bar=meter, examine=[k], inspect_bass=True)
    phases = new.pop("bass_phase")
    assert old == new
    if change in ("tap", "empty"):
        assert not phases
        return
    row, = phases
    target = ticks[k] + round(.004*rate) + (delta if change == "full" else 0)
    assert row["status"] == "bass_phase" and row["slot"] == k
    assert abs(row["frame"]-target)*1_000_000 <= 250*rate
    assert np.ptp(row["measurements"])*1_000_000 <= 250*rate
    assert json.dumps(phases, allow_nan=False)
    if change == "full":
        assert row["frame"] == target


@pytest.mark.parametrize("rate", [16000, 44100, 48000, 96000])
def test_three_quarters_near_midpoint(rate):
    # A shift can move a pulse into the final five percent of its cell.
    wave, ticks, k, time = pulses(rate=rate, meter=3, part=2, offset=round(.04*rate))
    ticks = ticks.copy()
    ticks[k+1] = ticks[k] + round(.0909*rate)
    report = bass_taps(wave, ticks, rate, beats_per_bar=3, examine=[k], inspect_bass=True)
    for field in ("cells", "bass_phase"):
        row, = report[field]
        assert abs(row["frame"]-time)*1_000_000 <= 250*rate
    ticks[k+1] = ticks[k]+2*(time-ticks[k])
    report = bass_taps(wave, ticks, rate, beats_per_bar=3, examine=[k], inspect_bass=True)
    assert not report["cells"]
    assert {q["status"] for q in report["unassigned"]} == {"bass_tap", "bass_phase"}


def test_membership_uses_both_neighbours_and_entire_interval():
    from superdj.pulse_bass_tap import _assigned

    ticks = np.asarray([8000, 12000, 16501, 20000])
    assert _assigned(ticks, 1, [-1999, 2250])
    assert not _assigned(ticks, 1, [-2000, 0])
    assert not _assigned(ticks, 1, [2250, 2251])
    assert not _assigned(ticks, 0, [-2000])
    assert not _assigned(ticks, 3, [1750])
