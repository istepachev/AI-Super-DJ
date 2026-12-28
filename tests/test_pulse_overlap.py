import numpy as np
import pytest

from superdj.pulse_overlap import recover_overlaps
from superdj.review_events import analyze_percussion


def scene(rate, gap, pitch, seed, polarity=1):
    grid = np.rint(rate*(.20+.083*np.arange(8))).astype(int)
    rng = np.random.default_rng(seed)
    t = np.arange(int(rate*1.1))/rate
    body = np.zeros((len(t), 2))
    target = int(grid[3]-round(.024*rate))
    first = target-round(rate*gap)
    s = np.arange(round(.07*rate))/rate
    envelope = np.exp(-s/.017)*np.clip((s+1/rate)/.0025, 0, 1)
    envelope *= np.clip((.07-s)/.005, 0, 1)
    bass = .28*np.sin(2*np.pi*(145*s-675*s*s)+.08)*envelope
    hi = .126*np.sin(2*np.pi*pitch*s+.18)*envelope
    body[first:first+len(s)] += bass[:,None]*[.85, 1.]
    body[target:target+len(s)] += hi[:,None]*[.85, polarity]
    accompaniment = (.025*np.sin(2*np.pi*91*t)+.019*np.sin(2*np.pi*362*t)
                     +.008*np.sin(2*np.pi*1114*t))[:,None]
    x = body+accompaniment*[1.,.55]+rng.normal(0,.0009,body.shape)
    y = body*[.91,.82]+accompaniment*.065+rng.normal(0,.00065,body.shape)
    blank = [dict(slot=i, guide=int(g), event=None, reason='unverified')
             for i,g in enumerate(grid)]
    return x.astype('float32'), y.astype('float32'), blank, first, target


def marked(rate, gap=.033, pitch=890):
    x, y, cells, first, second = scene(rate, gap, pitch, 891)
    cells[2].update(frame=first, reason="joint_break",
                    event=dict(offset=first-cells[2]['guide'], method="joint_break"))
    return x, y, cells, second


@pytest.mark.parametrize("rate", [44100, 48000, 96000])
@pytest.mark.parametrize("gap", [.033, .039, .046])
def test_quiet_stroke_in_previous_bass(rate, gap):
    x, y, rows, expected = marked(rate, gap)
    found = recover_overlaps(x, y[371:], rows, rate, drum_start=371)
    assert all(old == new for i, (old,new) in enumerate(zip(rows, found)) if i != 3)
    assert abs(found[3]["frame"]-expected) <= 1
    assert found[3]["reason"] == "overlapping_tone"
    assert len(found[3]["event"]["support"]) == 2
    assert not rows[3].get("event")
    assert recover_overlaps(x, y, found, rate) == found


@pytest.mark.parametrize("rate, gap, pitch", [(44100,.033,890), (48000,.035,1025),
                                              (48000,.039,725), (96000,.041,1275)])
def test_independent_full_detection(rate, gap, pitch):
    x, y, rows, first, second = scene(rate, gap, pitch, 891)
    observed = analyze_percussion(x, y, [r["guide"] for r in rows], rate)
    assert [r["slot"] for r in observed if r.get("event")] == [2, 3]
    for u, tick in zip(observed[2:4], (first, second)):
        assert abs(u["frame"]-tick)*1.e6 <= 250*rate


def test_no_late_evidence_or_foreign_waveform():
    x, y, rows, tick = marked(48000)
    for shift in (-144, 24, 48, 816):
        assert recover_overlaps(x, np.roll(y, shift, axis=0), rows, 48000) == rows
    assert recover_overlaps(x[::-1], y, rows, 48000) == rows
    assert recover_overlaps(x, y[::-1], rows, 48000) == rows
    assert recover_overlaps(np.zeros_like(x), y, rows, 48000) == rows
    assert recover_overlaps(x, np.zeros_like(y), rows, 48000) == rows
    for flag in ("manual", "locked", "clipped"):
        guarded = [dict(r, **{flag:True}) if i==3 else r for i,r in enumerate(rows)]
        assert recover_overlaps(x, y, guarded, 48000) == guarded
    with pytest.raises(ValueError):
        recover_overlaps(x, y, rows, 48000, drum_start=1)
    with pytest.raises(ValueError):
        recover_overlaps(x, y, rows[::-1], 48000)


@pytest.mark.parametrize("pitch, rise, gap", [(3350, 0., .02452), (870,.0025,.0249)])
def test_close_pair_is_distinct_and_not_a_stretch_anchor(pitch,rise,gap):
    rate = 48000
    t = np.arange(rate)/rate
    rng = np.random.default_rng(5198)
    s = t[:round(.070*rate)]
    base = (.025*np.sin(2*np.pi*91*t)+.019*np.sin(2*np.pi*362*t)
            +.008*np.sin(2*np.pi*1114*t))[:,None]
    body = np.zeros((len(t), 2))
    target = 24000
    first = target-round(gap*rate)
    for at, hz, level in [(first, 870 if not rise else 142, .28), (target,pitch,.126)]:
        phase = .35 if hz > 1000 else .18
        pulse = level*np.sin(2*np.pi*hz*s+phase)*np.exp(-s/.017)
        pulse *= np.clip((s+1/rate)/max(1./rate, rise), 0., 1.)
        body[at:at+len(s)] += pulse[:,None]*[.85,1.]
    x = (body+base*[1., .55]+rng.normal(0., .0009, body.shape)).astype('float32')
    y = (body*[.91, .82]+base*.065+rng.normal(0., .00065, body.shape)).astype('float32')
    grid = target+round(.029*rate)+np.arange(-3,5)*round(.083*rate)
    rows = [dict(slot=j, guide=int(k), event=None, reason='unverified') for j,k in enumerate(grid)]
    rows[2].update(frame=first,reason="joint_break",
                   event=dict(offset=int(first-grid[2]),method="joint_break"))
    found = recover_overlaps(x, y, rows, rate)
    assert found[3]["event"] and found[3]["event"]["close_pair"]
    assert abs(found[3]["frame"]-target) <= 2
    assert not recover_overlaps(x, np.roll(y, 96, axis=0), rows, rate)[3]["event"]
