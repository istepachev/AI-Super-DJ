"""Hard cases selected from a wider noise/overlap sweep, now regressions."""
import numpy as np
import pytest

from superdj.pulse_overlap import recover_overlaps
from superdj.review_events import analyze_percussion


def _sequence(seed, rate, meter, mode, step):
    # Independent recording and estimate noise, all times in source frames.
    rng = np.random.default_rng(seed)
    count = 16*meter
    delta = step*np.linspace(.98, 1.02, count)
    g = np.rint((.3+np.r_[0, np.cumsum(delta[:-1])])*rate).astype(int)
    t = np.arange(g[-1]+int(.32*rate))/rate
    a = np.zeros((len(t), 2))
    refs = {}
    for i, pos in enumerate(g):
        if i % 9 in (1,7) or (i % 5 == 0 and i > 16):
            continue
        rad = round(.36*rate*step)
        start = int(pos+rng.integers(-rad, rad))
        kind = (7*i+3) % 5
        s = np.arange(round(.070*rate))/rate
        if kind == 3:
            y = rng.normal(0, .45, len(s))
        else:
            phase = (145*s-675*s*s, 80*s+450*s*s, 870*s, 0, 3350*s)[kind]
            y = np.sin(2*np.pi*phase+(.08,.31,.18,0,.35)[kind])
        volume = .28*(.45 if i % 4 == 3 else 1)
        rise = (.0, .00055, .0025)[mode]
        y *= volume*np.exp(-s/.017)*np.clip((s+1/rate)/max(1/rate, rise), 0, 1)
        y *= np.clip((.07-s)/.005, 0, 1)
        a[start:start+len(y)] += y[:,None]*[.85, (-1)**(i//9)]
        refs[i] = start
    b = (.025*np.sin(2*np.pi*91*t)+.019*np.sin(2*np.pi*362*t)
         +.008*np.sin(2*np.pi*1114*t))[:,None]
    x = a+b*[1., .55]+rng.normal(0, .0009, a.shape)
    y = a*[.91, .82]+b*.065+rng.normal(0, .00065, a.shape)
    return x.astype('float32'), y.astype('float32'), g, refs


@pytest.mark.parametrize("seed,rate,meter,mode,step,slot", [
    (1729750890,44100,3,2,.145,6), (1729754170,48000,3,2,.083,6),
    (270168901,44100,3,2,.083,6), (270154461,44100,4,0,.083,39)])
def test_measure_bass_under_an_earlier_stroke(seed,rate,meter,mode,step,slot):
    x, y, g, truth = _sequence(seed,rate,meter,mode,step)
    rows = analyze_percussion(x,y,g,rate,beats_per_bar=meter)
    assert {u["slot"] for u in rows if u.get("event")} == set(truth)
    for i, t in truth.items():
        assert abs(rows[i]["frame"]-t)*1.e6 <= rate*250
    event = rows[slot]["event"]
    assert len(event["support"]) >= 2
    assert "bass_step" in event or "bass_envelope" in event
    prior = event.get("prior")
    old = dict(rows[slot], event=prior, frame=event.get("prior_frame"),
               reason=prior["method"] if prior else "unverified")
    before = list(rows)
    before[slot] = old
    cropped = recover_overlaps(x, y[801:], before, rate, drum_start=801)
    assert cropped[slot] == rows[slot]
    assert recover_overlaps(x, y, cropped, rate) == cropped
    for shift in (round(rate*.001), -round(rate*.003), round(rate*.017)):
        assert recover_overlaps(x, np.roll(y, shift, axis=0), before, rate)[slot] == old
    for restriction in ("manual", "locked", "clipped"):
        before[slot] = dict(old, **{restriction: True})
        assert recover_overlaps(x,y,before,rate)[slot] == before[slot]
