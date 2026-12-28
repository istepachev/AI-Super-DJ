"""Known delays for individual bass strikes, without a tempo snap."""
import copy
import json

import numpy as np
import pytest

from superdj.pulse_family import trace_bass_families
from superdj.pulse_map import _repeats


def example(rate, meter, division=0, *, pad=0, pitched=False, stereo=False, steady=False):
    rng = np.random.default_rng(rate+division)
    n = 5*meter
    grid = np.rint((.6+np.arange(4*n)*.122)*rate).astype(int)
    target = grid[division::4]+np.rint(
        (.006-.00135*np.arange(n)+rng.uniform(-.000042,.000042,n))*rate).astype(int)
    wave = np.zeros((int(grid[-1]+.65*rate),2))
    t = np.arange(round(rate*.201))/rate
    phase = 2*np.pi*(39*t+70*.045*(1-np.exp(-t/.045)))
    hit = .22*np.sin(phase)*np.minimum(220*t,1.)*np.exp(-5*t)
    absent = [2,3*meter+1]
    truth = {}
    rows = []
    for i, guide in enumerate(grid):
        p = dict(slot=i, guide=int(guide), event=None, frame=None)
        rows.append(p)
        if i%4 != division or i//4 in absent:
            continue
        at = int(target[i//4])
        truth[i] = at
        if steady:
            continue
        wave[at:at+len(t)] += hit[:,None]*([1,-.95] if stereo else [1,.92])
        if i//4 in (0, 2*meter):
            p.update(frame=at, event=dict(method="multiband",offset=at-int(guide)))
        else:
            p.update(bass_body=dict(region=at+round(.0011*rate), corroborated=True))
    clock = np.arange(len(wave))/rate
    if steady:
        wave[:] = (.15*np.sin(2*np.pi*71*clock))[:,None]
        rows[division]["bass_body"] = dict(region=int(target[0]), corroborated=True)
    mix = wave.copy()
    if pitched:
        mix += (.022*np.sin(2*np.pi*68.6*clock)+.011*np.sin(2*np.pi*137.2*clock))[:,None]
    return mix, wave[pad:], rows, truth


@pytest.mark.parametrize("rate,meter,phase", [(16000,3,2),(44100,4,0),(48000,3,1),(96000,4,3)])
def test_meter_and_known_subdivision_jitter(rate,meter,phase):
    pad = round(rate*.023)
    x,y,rows,truth = example(rate,meter,phase,pad=pad,stereo=phase==1)
    original = copy.deepcopy(rows)
    out = trace_bass_families(x,y,rows,rate,drum_start=pad,beats_per_bar=meter)
    assert rows == original
    json.dumps(out, allow_nan=False)
    group, = out["families"]
    assert group["reference_bars"] == 2
    measured = {p["slot"]: p["source_frame"] for p in group["positions"] if p["status"]=="relative"}
    assert set(measured) == set(truth)
    assert max(abs(measured[i]-t) for i,t in truth.items()) <= 1
    assert group["drift"]["check_clock"]
    assert group["drift"]["held_bar_worst_us"] < 250


@pytest.mark.parametrize("gain",[1.,2.])
def test_tone_mask_no_inferred_strokes_or_approval(gain):
    rate = 48000
    x,y,rows,truth = example(rate,4,pitched=True)
    x = y+gain*(x-y)
    for j,key in ((1,"locked"),(5,"manual"),(11,"clipped")):
        rows[4*j][key] = True
        truth.pop(4*j)
    group, = trace_bass_families(x,y,rows,rate)["families"]
    hits = [p for p in group["positions"] if p["status"]=="relative"]
    assert {p["slot"] for p in hits} == set(truth)
    assert all(abs(p["source_frame"]-truth[p["slot"]]) <= 12 for p in hits)
    if gain == 2:
        assert any("carrier_hz" in p for p in hits)
    assert all("event" not in p for p in hits)
    assert sum(bool(row.get("event")) for row in rows) == 2


def test_single_seed_cannot_certify_an_onset():
    x,y,rows,_ = example(32000,3,3)
    for row in rows:
        if row.get("event"):
            row.update(bass_body=dict(region=row["frame"],corroborated=True),frame=None,event=None)
    group, = trace_bass_families(x,y,rows,32000,beats_per_bar=3)["families"]
    assert group["seed_is_region"] and group["references"] == []
    assert all(not row.get("event") for row in rows)
    # A perfectly correlated sustained tone still is not an attack.
    x,y,rows,_ = example(32000,3,3,steady=True)
    assert not trace_bass_families(x,y,rows,32000,beats_per_bar=3)["families"]


@pytest.mark.parametrize("delay", [-.017,.017])
def test_shifted_stem_no_false_alignment(delay):
    rate = 24000
    x,y,rows,_ = example(rate,4)
    for row in rows:
        if row["event"]:
            row["frame"] += round(rate*delay)
            row["event"]["offset"] += round(rate*delay)
    out = trace_bass_families(x,np.roll(y,round(rate*delay),axis=0),rows,rate)
    assert not [p for group in out["families"] for p in group["positions"]
                if p["status"]=="relative"]


class Reader:
    def __init__(self, x):
        self.x, self.frames = x, len(x)

    def seek(self, k):
        self.k = k

    def read(self, n, **kwargs):
        return self.x[self.k:self.k+n]


def test_bounded_preflight_with_shorter_drum_layer():
    rate = 32000
    x,y,rows,truth = example(rate,3,pad=320)
    ticks = np.array([v["guide"] for v in rows])
    summary, = _repeats(Reader(x),Reader(y),-320,ticks,rows,rate,3)
    assert summary["drift"]["check_clock"]
    assert {s for s,state,*_ in summary["cells"] if state=="relative"} == set(truth)
    assert not _repeats(Reader(x),Reader(y[:rate]),-320,ticks,rows,rate,3)


def test_invalid_provenance_and_clock():
    x,y,rows,_ = example(32000,3)
    with pytest.raises(ValueError):
        trace_bass_families(x,y,rows,32000,drum_start=1)
    with pytest.raises(ValueError):
        trace_bass_families(x,y,rows,32000,beats_per_bar=5)
    rows[0]["frame"] += 1
    with pytest.raises(ValueError):
        trace_bass_families(x,y,rows,32000)
