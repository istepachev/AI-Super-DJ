"""An overlapping partial must not become a second transient without evidence."""
import numpy as np
import pytest

from superdj.pulse_bursts import noisy_pickup
from superdj.pulse_underlay import recover_underlay


def two_hits(rate=44100, gap=.0277, include=True, shift=0.):
    ticks = np.rint(rate * np.arange(.18, .18+4*.083-.01, .083)).astype(int)
    start = ticks[1]+round(rate*.028)
    second = start+round(rate*gap)
    n = round(rate*.64)
    rng = np.random.default_rng(31233)
    audio = np.zeros((n, 2))
    t = np.arange(round(.07*rate))/rate
    env = np.exp(-t/.017)*np.minimum(1., (t+1/rate)/.00055)*np.clip((.07-t)/.005, 0., 1.)
    lead = .28*np.sin(2*np.pi*3350*t+.35)*env
    tail = .126*np.sin(2*np.pi*(80*t+450*t*t)+.31)*env
    audio[start:start+len(t)] += lead[:, None]*[.85,-1.]
    if include:
        audio[second:second+len(t)] += tail[:, None]*[.85,-1.]
    s = np.arange(n)/rate
    base = .025*np.sin(2*np.pi*91*s)+.019*np.sin(2*np.pi*362*s)+.008*np.sin(2*np.pi*1114*s)
    x = audio+base[:, None]*[1.,.55]+rng.normal(0,.0009,audio.shape)
    y = audio*[.91,.82]+base[:, None]*.065+rng.normal(0,.00065,audio.shape)
    records = [dict(slot=i, guide=int(g), frame=None, reason="unverified", event=None)
               for i,g in enumerate(ticks)]
    records[1].update(frame=int(start), reason="previous", event=dict(offset=int(start-ticks[1])))
    return x.astype("float32"), np.roll(y.astype("float32"),round(rate*shift),axis=0),records,second


@pytest.mark.parametrize("rate", [44100,48000])
def test_second_bass_beneath_high_tail(rate):
    x,y,rows,expected = two_hits(rate)
    found = recover_underlay(x,y,rows,rate)
    assert rows[2]["frame"] is None
    assert found[1] == rows[1] and found[3] == rows[3]
    assert found[2]["reason"] == "separate_partial"
    assert abs(found[2]["frame"]-expected) <= 2
    assert len(found[2]["event"]["support"]) >= 2


def test_absent_displaced_or_locked_never_moved():
    for opts in [dict(include=False), dict(shift=.017), dict(shift=-.017)]:
        x,y,rows,_ = two_hits(**opts)
        assert recover_underlay(x,y,rows,44100) == rows
    x,y,rows,_ = two_hits()
    rows[2]["locked"] = True
    assert recover_underlay(x,y,rows,44100) == rows


def test_noisy_pickup_needs_two_signals():
    rate = 48000
    rng = np.random.default_rng(13)
    frame = rate//4
    noise = rng.normal(0,.2,2100)
    s = np.arange(len(noise))/rate
    noise *= np.minimum(1.,(s+1./rate)/.0004)*np.exp(-s/.016)
    x,y = [rng.normal(0,.0005,(rate//2,2)).astype('float32') for _ in range(2)]
    for buf,pan in [(x,[.8,-1.]),(y,[.85,-.91])]:
        buf[frame:frame+len(noise)] += noise[:,None]*pan
    front = noisy_pickup(x,y,frame+30,rate)
    assert front and abs(front[0]-frame) <= 3
    assert noisy_pickup(x,np.roll(y,64,axis=0),frame+30,rate) is None
    assert noisy_pickup(np.zeros_like(x),y,frame+30,rate) is None
