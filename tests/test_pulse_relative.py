from copy import deepcopy

import numpy as np
import pytest

from superdj.pulse_relative import inspect_relative


def scene(rate=48000, meter=4):
    rng = np.random.default_rng(81501)
    count = 12*meter
    grid = np.rint((.35+np.arange(count)*.1)*rate).astype(int)
    origin = 1001
    x = rng.normal(0, .0032, (grid[-1]+round(.30*rate), 2))
    t = np.arange(round(.09*rate))/rate
    pulse = rng.normal(0., .18, len(t))*np.exp(-t/.037)
    witnesses = {0: -round(.006*rate), 4: round(.012*rate)}
    actual = {0: witnesses[0], 4*meter: round(.019*rate), 8*meter: -round(.014*rate)}
    for slot, offset in actual.items():
        start = grid[slot]+offset
        x[start:start+len(t)] += pulse[:, None]*[1., .78]
    passes = []
    for j in range(5):
        start = origin+j*round(rate*.013)
        rows = []
        for i, g in enumerate(grid):
            row = dict(slot=i, guide=int(g+origin-start), frame=None, event=None)
            if i in witnesses:
                row.update(frame=row["guide"]+witnesses[i], event=dict(offset=witnesses[i]))
            rows.append(row)
        passes.append(dict(start=start, stop=origin+len(x), rows=rows))
    return x.astype("float32"), passes, origin, actual


@pytest.mark.parametrize("rate,meter", [(44100,3), (48000,4)])
def test_recurring_source_segment_is_a_separate_position(rate, meter):
    x, passes, origin, offsets = scene(rate, meter)
    original = deepcopy(passes)
    result = inspect_relative(x, passes, rate, origin=origin, beats_per_bar=meter)
    assert passes == original
    assert result["status"] == "measured" and result["reference_count"] == 2
    matches = {r["slot"]: r for r in result["cells"] if r["status"] == "relative"}
    assert set(matches) == {4*meter, 8*meter}
    for i, r in matches.items():
        assert r["relative_frame"] == r["guide"]+offsets[i]
        assert r["spread_samples"] <= 1
        assert {p["peer"] for p in r["matches"]} == {0}
        assert "frame" not in r and "event" not in r


def test_regular_tone_glitches_and_silence_do_not_fill_beats():
    x, contexts, start, _ = scene()
    tone = np.sin(np.arange(len(x))*2*np.pi*237/48000)
    for probe in (np.zeros_like(x), np.column_stack((tone, tone)), x*0.+.4):
        assert all(r["status"] == "unconfirmed" for r in inspect_relative(
            probe, contexts, 48000, origin=start, examine=[8,16,32])["cells"])


def test_locked_events_and_reused_origins_are_not_votes():
    x, contexts, start, _ = scene()
    contexts[0]["rows"][0]["event"]["manual"] = True
    contexts[1]["rows"][16]["locked"] = True
    result = inspect_relative(x, contexts, 48000, origin=start, examine=[16,32])
    assert [r["slot"] for r in result["cells"]] == [32]
    assert result["cells"][0]["status"] == "unconfirmed"
    assert inspect_relative(x, contexts[:3], 48000, origin=start)["status"] == "insufficient_contexts"
    with pytest.raises(ValueError):
        inspect_relative(x, contexts*2, 48000, origin=start)
    with pytest.raises(ValueError):
        inspect_relative(x, contexts, 48000, origin=start, examine=[-1])


def test_quiet_fft_tail_never_becomes_a_loud_match():
    from superdj.pulse_relative import _scores
    clock, reach = 4000, 3000
    source = np.zeros(2*clock, dtype=np.float32)
    source[clock:clock+500] = np.random.default_rng(42).normal(0, .2, 500)
    search = np.roll(source, 2500)[None, :]
    scores = _scores(source, search, clock, 0, 500, reach)[0]
    assert np.all(scores[:reach+2000] == 0.)
    assert np.all(abs(scores) <= 1.)
    assert np.argmax(scores) == reach+2500
    assert scores.max() == pytest.approx(1., abs=1.e-6)


def test_shared_backing_cannot_take_silent_exception():
    from superdj.pulse_relative import _contrast
    z = np.random.default_rng(13).normal(0., .0002, (8000, 2))
    z[4000:] *= 30
    assert _contrast(z, z, 4000, 4000, 48000, dry=(z, z)) is None
    mute = z.copy()
    mute[:4000] = 0.
    assert _contrast(z, z, 4000, 4000, 48000, dry=(mute, z)) is None
    got = _contrast(z, z, 4000, 4000, 48000, dry=(mute, mute))
    assert got and got["silent_prefix"]
