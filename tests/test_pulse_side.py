"""An inter-channel predictor must never turn bed leakage into a new beat."""
import numpy as np
import pytest

from superdj import pulse_side
from superdj.pulse_reconcile import merge_observations


def scene(rate, j):
    rng=np.random.default_rng(j*43+15211)
    t=np.arange(round(.185*rate))/rate
    p=round(.085*rate)
    w=rng.uniform(-.00035,.00027)
    mat=np.array([t,t+w]).T
    bed=(.05*np.sin(2*np.pi*rng.uniform(180.,380.)*mat+rng.uniform())+
         .03*np.sin(2*np.pi*rng.uniform(43.,89.)*mat+.63))
    bed[:,1]*=rng.uniform(.68,1.14)
    src=bed+rng.normal(0,.0007,(len(t),2))
    t2=np.arange(round(.063*rate))/rate
    f0=rng.uniform(106,202)
    f1=rng.uniform(44,81)
    width=rng.uniform(.012,.035)
    phase=2*np.pi*(f1*t2+(f0-f1)*width*(1-np.exp(-t2/width)))
    env=np.clip((t2+1./rate)/rng.uniform(.00015,.0021),0.,1.)*np.exp(-t2/.017)
    u=env*np.sin(phase+rng.uniform(.1,2.4))*rng.uniform(.12,.22)
    stroke=u[:,None]*[1.,-.74]
    src[p:p+len(u)] += stroke
    return src,bed,stroke,p


def evidence(frame=4100, reason="multiband"):
    return dict(slot=0, frame=frame, guide=4000, event={"offset": frame-4000}, reason=reason)


def example(t=4200, noise=.02):
    trials=[dict(frame=t+i, first=t, noise=noise) for i in [-1, 0, 1]]
    return t, dict(original=trials, layer=trials)


def test_delay_and_reliability():
    x, bed, stroke, p = scene(48000, 0)
    before=x.copy()
    for delta in (0,-17,17,-816,816):
        y=bed*.14
        y[p+delta:p+delta+len(stroke)]+=stroke*[.93,.98]
        hit=pulse_side._paired(x, y, p-43, 48000)
        if delta:
            assert hit is None
        else:
            assert hit and abs(hit[0]-p)<=12
    np.testing.assert_array_equal(x,before)


@pytest.mark.parametrize("flag", ["manual","locked","clipped","close_pair","chirp_fit"])
def test_keep_user_locks(monkeypatch,flag):
    row=evidence()
    row["event"][flag]=True
    def fail(*args):
        raise AssertionError("locked row was evaluated")
    monkeypatch.setattr(pulse_side,"_paired",fail)
    assert pulse_side.refine(None,None,[4000],48000,0,[row],[dict(frame=3548)],[])==[]


def test_independent_later_rise_preserved_and_no_duplicates(monkeypatch):
    prior=evidence(frame=4001,reason="paired_edge")
    monkeypatch.setattr(pulse_side,"_paired",lambda *args:example(4120))
    def run(props):
        return pulse_side.refine(None,None,[3900],48000,100,[prior],[dict(frame=3456)],props)
    props=run([])
    assert len(props)==1 and props[0]["action"]=="additional"
    assert props[0]["trials"]==[4219,4220,4221]
    result=merge_observations([prior],props,48000)[0]
    assert result["frame"]==4001 and result["secondary_onsets"][0]["frame"]==4220
    assert run(props)==props
    assert run([dict(props[0],frame=4290)])==[dict(props[0],frame=4290)]
    monkeypatch.setattr(pulse_side,"_paired",lambda *args:example(4045))
    assert run([])==[]


def test_focused_low_edge_only_when_source_is_clear(monkeypatch):
    row=evidence()
    active=dict(action="refinement", slot=0, frame=4120, prior_frame=4100,
                timing_reference="original",source_method="spectrum")
    def run(t,noise):
        monkeypatch.setattr(pulse_side,"_paired",lambda *args:example(t,noise))
        return pulse_side.refine(None,None,[4000],48000,0,[row],
                                 [dict(frame=4120,reason="spectrum")],[active])
    assert run(4125,.01)==run(4169,.01)==run(4140,.051)==[active]
    props=run(4140,.03)
    assert props[0]["superseded"]==active
    assert merge_observations([row],props,48000)[0]["frame"]==4140
    assert "superseded" not in active


def test_reject_crossing_and_double_count():
    rows=[evidence(),dict(slot=1,frame=5450)]
    assert not pulse_side._contained(5050,0,[4000,6000],rows,0,48000,{})
    assert not pulse_side._contained(4440,0,[4000,6000],rows,0,48000,{})
    assert pulse_side._contained(4199,0,[4000,6000],rows,0,48000,{})
    assert not pulse_side._contained(4199,0,[4000,6000],rows,0,48000,{1:[dict(frame=5400)]})
