from copy import deepcopy

import numpy as np
import pytest

from superdj.pulse_chirp import inspect_bodies
from superdj.pulse_sweeps import refine_sweeps


def make_low(rate, meter=4, seed=773, *, bed=.035, buzz=.001, tilt=1., edge=.010, antiphase=False):
    rng = np.random.default_rng(seed)
    n = 4*meter*4
    q = np.rint(rate*(.45+np.arange(n)*.1504)).astype(int)
    jitter = np.rint(rng.uniform(-.031,.031,n)*rate).astype(int)
    total = int(q[-1]+.8*rate)
    template = np.zeros((total,2))
    t = np.arange(round(rate*.187))/rate
    truth={}
    for j in range(0,n,2):
        if j%7==3:
            continue
        at = q[j]+jitter[j]
        truth[j] = at
        base = rng.uniform(39,57)
        fall = tilt*rng.uniform(76,129)
        tau = rng.uniform(.027,.056)
        wave = np.sin(2*np.pi*(base*t+fall*tau*(-np.expm1(-t/tau))))
        g = np.minimum(1.,(t+1/rate)/edge)
        gain = .36*g*np.clip((.181-t)/.066,0,1)
        template[at:at+len(t)] += (gain*wave)[:,None]*np.array([1.,-.9 if antiphase else .93])
    k = np.arange(total)/rate
    mid = sum(np.sin(2*np.pi*f*k) for f in (162,309,855))
    low = np.sin(2*np.pi*88*k)
    mix = template+bed*(low+mid)[:,None]+rng.normal(0, .1*bed, template.shape)
    layer = template+rng.normal(0,buzz,template.shape)
    return mix.astype('f'),layer.astype('f'),q,truth


def empty(q):
    return [dict(slot=i, guide=int(h), reason="missing", event=None) for i,h in enumerate(q)]


@pytest.mark.parametrize("rate,meter", [(44100,3), (48000,4)])
def test_slow_chirp_without_an_initial_click(rate, meter):
    raw, drums, ticks, refs = make_low(rate, meter=meter, antiphase=(meter==3))
    for shift in (-.010375, 0., .010375):
        start = round(rate*.178)
        cells = empty(ticks+round(rate*shift))
        previous = deepcopy(cells)
        result = refine_sweeps(raw, drums[start:], cells, rate, drum_start=start)
        assert cells == previous
        expected = set(refs)
        got = {i for i,row in enumerate(result) if row.get('frame') is not None}
        assert expected == got
        assert all(abs(result[i]["frame"]-f)*1.e6 <= 250*rate for i,f in refs.items())
        for i in got:
            trace = result[i]["event"]["chirp_fit"]
            assert trace["body"]["corroborated"] and trace["previous_frame"] is None
            assert abs(trace["body"]["region"]-refs[i]) < .002*rate


def test_sweep_adjustment_is_idempotent_respects_prior_rows_and_never_moves_a_lock():
    rate = 48000
    x, y, g, truth = make_low(rate)
    observations = empty(g)
    for i,start in truth.items():
        f = int(start+round(.0006*rate))
        observations[i].update(event=dict(method="sweep",offset=f-int(g[i])), frame=f, reason="sweep")
    special = list(truth)[:3]
    for i, name in zip(special, ("locked","manual","clipped")):
        observations[i][name] = True
    old = deepcopy(observations)
    found = refine_sweeps(x,y,observations,rate)
    assert old == observations
    assert all(old[i] == found[i] for i in special)
    assert {i for i,row in enumerate(found) if row.get("frame") is not None} == set(truth)
    assert all(abs(found[i]["frame"] - f)*1.e6 <= 250*rate
               for i,f in truth.items() if i not in special)
    assert found == refine_sweeps(x,y,found,rate)


def test_body_evidence_is_not_an_attack_and_contradicting_signals_do_not_count():
    rate = 44100
    x, y, ticks, refs = make_low(rate)
    for layer in (np.roll(y,round(.017*rate),axis=0), np.roll(y,round(.002*rate),axis=0),
                  np.zeros_like(y)):
        result = inspect_bodies(x,layer,ticks,rate)
        assert not any(p["corroborated"] for p in result)
        assert all(not p.get("event") for p in refine_sweeps(x,layer,empty(ticks),rate))
    # Sustain, level changes and stationary notes are not swept drums.
    f, b, q, _ = make_low(rate, tilt=0.)
    assert not any(p["corroborated"] for p in inspect_bodies(f,b,q,rate))
    assert not any(p.get("event") for p in refine_sweeps(f,b,empty(q),rate))
    with pytest.raises(ValueError):
        inspect_bodies(x,y,ticks,rate,drum_start=1)
    with pytest.raises(ValueError):
        inspect_bodies(x,y,ticks,rate,mask=[])
