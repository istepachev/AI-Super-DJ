import numpy as np
import pytest

from superdj.pulse_joint import refine_joint, triangulate


def waveform(rate, *, n=8, opposite=True):
    rng = np.random.default_rng(2781)
    g = np.rint(rate * (.3+.113*np.arange(n))).astype(int)
    truth = g + np.rint(rate*.001*np.array([3,-6,9,13,-8,12,5,-11])).astype(int)
    x = rng.normal(0,.00024,(int(g[-1]+.31*rate),2))
    y = rng.normal(0,.00011,x.shape)
    rows = []
    for i, t in enumerate(truth):
        if i not in (2,7):
            seconds = np.arange(round(.041*rate))/rate
            a = .16*np.exp(-seconds/.009)*rng.normal(size=len(seconds))
            edge = np.column_stack((a,-a if opposite else .65*a))
            x[t:t+len(edge)] += edge
            y[t:t+len(edge)] += .76*edge
        rows.append(dict(slot=i,guide=int(g[i]),frame=None,event=None,reason="no_verified_rise"))
    return x,y,truth,rows


@pytest.mark.parametrize("rate", [16000, 44100, 48000, 96000])
def test_new_edges_have_both_origins_and_keep_silent_cells_empty(rate):
    x,y,t,rows = waveform(rate)
    trim = rate//10
    got = refine_joint(x, y[trim:-trim], rows, rate, drum_start=trim)
    assert all(r["frame"] is None for r in rows)
    for i, row in enumerate(got):
        if i in (2,7):
            assert row["event"] is None and row["frame"] is None
            continue
        evidence = row["event"]["proof"]
        assert evidence["action"] == "new"
        assert len(evidence["waveforms"])==2 and len(evidence["trials"])==6
        assert evidence["spread_us"]<=250
        assert abs(row["frame"]-int(t[i]))<=1
        assert row["frame"] == row["guide"]+row["event"]["offset"]


@pytest.mark.parametrize("shift", [-.017,.017])
def test_shifted_isolated_layer_never_retimes_the_original(shift):
    rate=48000
    x,y,t,rows = waveform(rate,opposite=False)
    assert not triangulate(x,np.roll(y,round(shift*rate),axis=0),rows,rate)


def test_refine_coarse_measurement_keep_different_instrument_and_locks():
    rate=48000
    x,y,t,rows = waveform(rate)
    for i, delta in [(0,72),(1,-22),(3,1500),(4,-28),(5,30),(6,25)]:
        k = int(t[i])+delta
        rows[i].update(frame=k,reason="multiband",
                       event=dict(method="multiband",offset=k-rows[i]["guide"]))
    rows[1]["locked"]=True
    rows[4]["manual"]=True
    rows[5]["clipped"]=True
    rows[6]["event"]["raw_agreement"]=True
    reports = triangulate(x,y,rows,rate)
    assert [(p["slot"],p["action"]) for p in reports] == [(0,"refinement"),(3,"additional")]
    got = refine_joint(x,y,rows,rate)
    assert abs(got[0]["frame"]-t[0])<=1
    assert got[0]["event"]["prior_frame"] == rows[0]["frame"]
    assert got[0]["event"]["prior"] == rows[0]["event"]
    assert got[1:]==rows[1:]


def test_reject_conflicting_geometry_and_no_signal():
    rate=48000
    x,y,t,rows = waveform(rate)
    assert not triangulate(x,np.zeros_like(y),rows,rate)
    for start in [-1,1,1.3,False]:
        with pytest.raises(ValueError):
            triangulate(x,y,rows,rate,drum_start=start)
    rows[3]["slot"] = 2
    with pytest.raises(ValueError):
        triangulate(x,y,rows,rate)


@pytest.mark.parametrize("rate", [16000, 44100, 48000, 96000])
def test_opposite_edges_of_half_millisecond_are_ambiguous(monkeypatch, rate):
    from superdj import pulse_joint
    from superdj.pulse_delay import waveform_needs_delay
    from superdj.pulse_masked import _confirm

    x, y, truth, _ = waveform(rate, opposite=False)
    t = int(truth[0])
    step = round(.0005*rate)
    assert step % 2 == 0
    reach = step//2
    assert pulse_joint._guard(x, y, t, rate)
    for n in (-reach, reach):
        moved = np.zeros_like(y)
        if n < 0:
            moved[:n] = y[-n:]
        else:
            moved[n:] = y[:-n]
        # All six readings independently satisfy the old inclusive test.
        old = _confirm(x, moved, t, rate)
        assert len(old) == 2 and waveform_needs_delay(old, rate)
        assert [d for v in old.values() for d in v["lag_samples"]] == [-n]*6
        assert pulse_joint._guard(x, moved, t, rate) is None
        with monkeypatch.context() as m:
            m.setattr(pulse_joint, "local_delay", lambda *args: None)
            assert pulse_joint._guard(x, moved, t, rate) is None
            assert pulse_joint._guard(x, y, t, rate)
        with monkeypatch.context() as m:
            m.setattr(pulse_joint, "local_delay", lambda *args: {"lag": 0.})
            assert pulse_joint._guard(x, moved, t, rate)


@pytest.mark.parametrize("reason", ["isolated_step", "variance", "impulse"])
def test_secondary_waveform_requires_the_same_evidence_as_replay(monkeypatch, reason):
    from superdj import pulse_native_edge as edge
    from superdj import pulse_delay
    rate = 48000
    x, y, truth, rows = waveform(rate, opposite=False)
    t = int(truth[0])
    rows = [dict(rows[0], frame=t+2100)]
    source = [dict(reason=reason, frame=t)]
    g = np.array([rows[0]["guide"]])
    monkeypatch.setattr(edge, "strong_edge", lambda *args: True)
    monkeypatch.setattr(edge, "consensus_source",
                        lambda *args: {0: ([t]*3, [t]*3)})
    monkeypatch.setattr(pulse_delay, "local_delay", lambda *args: None)
    proposals, _ = edge.transfer(x, y, g, rows, source, rate, 0)
    assert bool(proposals) == (reason == "impulse")
    monkeypatch.setattr(pulse_delay, "local_delay", lambda *args: {"lag": 0.})
    checked, _ = edge.transfer(x, y, g, rows, source, rate, 0)
    assert len(checked) == 1 and checked[0]["action"] == "additional"
    assert checked[0]["validation"]["broadband_delay"]["lag"] == 0.
