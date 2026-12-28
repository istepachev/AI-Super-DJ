"""An overlapping onset is a separate measurement, never a second vote."""
import numpy as np
import pytest

from superdj import pulse_doublet
from superdj.pulse_reconcile import merge_observations


def collision(rate, kind, lag=0., seed=5535):
    rng = np.random.default_rng(seed)
    t = np.arange(round(.35*rate))/rate
    p = round(.15*rate)
    offset = round((.002 if kind == "noise" else .013)*rate)
    q = p+offset
    bed = rng.normal(0., .00065, (len(t), 2))
    age = t-p/rate
    decay = np.exp(-age/.018)*(age >= 0)
    bed += (.065*np.sin(2*np.pi*133*age)*decay)[:, None]*[1., .86]
    u = t[:round(.032*rate)]
    if kind == "noise":
        hit = np.diff(rng.normal(0, .08, len(u)+1))*np.exp(-u/.02)
    else:
        hit = .22*np.sin(2*np.pi*589*u+.52)*np.clip(u/.0015,0,1)*np.exp(-u/.022)
    y = bed*.81
    y += rng.normal(0, .0005, y.shape)
    x = bed.copy()
    x[q:q+len(hit)] += hit[:,None]*[1.,-.51]
    start = q+round(lag*rate)
    y[start:start+len(hit)] += hit[:,None]*[.83,-.43]
    return x, y, p, q


@pytest.mark.parametrize("rate", [44100,48000,96000])
def test_close_burst_after_drum_with_nonzero_origin(rate):
    x, y, p, q = collision(rate, "noise")
    row = dict(slot=0, frame=p+202, guide=p+202, reason="multiband", event=dict(offset=0))
    def run(layer, r=row, proposals=None):
        return pulse_doublet.additional(x, layer, np.array([p]), rate, 202, [r], [{}], proposals or [])
    hits = run(y)
    assert len(hits) == 1
    proof = hits[0]
    assert proof["source_method"]=="noise_burst"
    assert abs(proof["frame"]-202-q)*1.e6 <= 125*rate
    assert [v["frame"] for v in proof["validation"]["source"]]==proof["trials"]
    assert run(y, proposals=hits)==run(y, dict(row, locked=True))==[]
    out = merge_observations([row], hits, rate)[0]
    assert out["frame"] == p+202 and out["secondary_onsets"] == hits
    for lag in (-.017,-.001,-.00035,.00035,.001,.017):
        assert not run(collision(rate, "noise",lag)[1])
    assert not run(np.zeros_like(y))


def test_secondary_pitch_without_repeated_source_is_not_a_witness(monkeypatch):
    x, y, p, q = collision(48000, "mid")
    obs = dict(slot=0,frame=p,event=dict(offset=0),guide=p,reason="multiband")
    raw = dict(reason="spectrum", frame=q,evidence=dict(peak_hz=590,concentration=.91,level=34))
    def query(layer=y):
        return pulse_doublet.additional(x, layer, np.array([p]),48000,0,[obs],[raw],[])
    monkeypatch.setattr(pulse_doublet, "stable_source", lambda *args: {})
    assert not query()
    monkeypatch.setattr(pulse_doublet, "stable_source", lambda *args: {0:[q,q-2,q+2]})
    assert query()[0]["source_method"] == "secondary_partial"
    for lag in (-.017, -.001, .001, .017):
        assert not query(collision(48000, "mid", lag)[1])
    monkeypatch.setattr(pulse_doublet, "stable_source", lambda *args: {0:[q,q-12,q+3]})
    assert not query()


def test_near_file_end():
    x,y,p,q = collision(44100, "noise")
    assert pulse_doublet._burst(x[:q+2],p,44100) is None
    assert pulse_doublet._mid(x[:q],y[:q],q,44100,530) is None
