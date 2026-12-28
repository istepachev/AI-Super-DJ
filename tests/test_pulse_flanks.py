
import numpy as np
import pytest

from superdj.pulse_flanks import recover_outer_hits
from superdj.review_events import analyze_percussion


def known(rate,delay=.043,digital=False,seed=23):
 q=np.rint((np.arange(16)*.125+.3)*rate).astype(int)
 g=(q+np.rint(np.array([-1]*8+[1]*8)*delay*rate).astype(int))
 rng=np.random.default_rng(seed)
 t=np.arange(round(.096*rate))/rate
 y=np.zeros((q[-1]+round(.3*rate),2),'f4')
 for i,at in enumerate(g):
  if i%4==0:w=np.sin(2*np.pi*(160*t-560*t*t)+.25)
  elif i%4==1:w=np.sin(2*np.pi*1100*t+.25)
  else:w=rng.normal(0,.4,len(t))
  envelope=np.exp(-t/.013)
  envelope[t>.043]=0
  y[at:at+len(t)]+=(.36*w*envelope)[:,None]*[.8,1]
 x=y.copy()
 if not digital:
  t=np.arange(len(x))/rate
  x+=.014*np.sin(2*np.pi*t*410)[:,None]+rng.normal(0,1.e-4,x.shape)
  y+=rng.normal(0,1.e-4,x.shape)
 rows=[dict(guide=int(t),slot=i,event=None,reason="missing")for i,t in enumerate(q)]
 return x,y,g,rows

@pytest.mark.parametrize("digital", [True,False])
@pytest.mark.parametrize("delay", [.041,.053,.059])
def test_hits_nearly_half_a_cell_early_and_late(digital,delay):
    x,y,g,rows = known(48000,delay,digital)
    guides = np.array([r["guide"] for r in rows])
    got = analyze_percussion(x,y,guides,48000)
    assert [v.get("frame") for v in got] == g.tolist()
    assert [v["guide"] for v in got] == guides.tolist()


def test_cropped_layer_and_misaligned_stem():
    x,y,g,rows = known(48000,.059,False)
    hits = recover_outer_hits(x,y[113:],rows,48000,drum_start=113)
    assert [v.get("frame") for v in hits] == g.tolist()
    for k in (132,816,-816):
        assert recover_outer_hits(x,np.roll(y,k,axis=0),rows,48000) == rows
    assert recover_outer_hits(x,np.zeros_like(y),rows,48000) == rows
    assert all("frame" not in r for r in rows)


def test_no_midpoint_fabrication_and_no_double_assignment():
    x,y,g,rows = known(48000,.0625,True)
    assert all(r.get("frame") is None for r in recover_outer_hits(x,y,rows,48000))
    x,y,g,rows = known(48000,.052,True)
    rows[0].update(frame=int(g[0]),event=dict(method="witness",offset=int(g[0])-rows[0]["guide"]))
    rows[2]["clipped"] = True
    observed = recover_outer_hits(x,y,rows,48000)
    assert observed[0] == rows[0] and observed[2] == rows[2]


def test_sustained_changes_are_not_new_hits():
    x,y,g,rows = known(48000)
    t = np.arange(len(x))/48000
    val = (.25*np.sin(2*np.pi*t*124))[:,None]*[1.,.75]
    assert recover_outer_hits(val,val.copy(),rows,48000)==rows
    with pytest.raises(ValueError):
        recover_outer_hits(x,y,rows,48000,drum_start=1)
