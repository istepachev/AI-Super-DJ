import numpy as np
import pytest

from superdj.pulse_clock import subdivision_guides
from superdj.pulse_reclock import propose_clock, compare_search


def evidence(meter, role, rate=16000, *, drift=.0046):
    rng=np.random.default_rng(619)
    n=meter*8
    q=np.rint((.65+np.arange(n+1)*.48)*rate).astype(int)
    start=0 if role=="head" else n
    guide=q+np.rint(((np.arange(n+1)-start)*drift+.025)*rate).astype(int)
    z=np.zeros((q[-1]+rate,2),np.float32)
    t=np.arange(round(.055*rate))/rate
    omit={3,9,16}
    for i,f in enumerate(q[:-1]):
        if i not in omit:
            kick=np.sin(2*np.pi*(154*t-740*t**2)+.3)
            attack=.48*kick+.21*rng.normal(size=len(t))
            z[f:f+len(t)]=(attack*np.exp(-t/.018))[:,None]*[1,-.9]
    src=z.copy()
    src+=(.019*np.sin(2*np.pi*460*np.arange(len(z))/rate))[:,None]
    return src,z,guide,q,omit


@pytest.mark.parametrize("meter",[3,4])
@pytest.mark.parametrize("role",["head","tail"])
def test_search_recovers_wrong_clock_without_filling_rests(meter,role):
    src,z,guide,q,omit=evidence(meter,role)
    rows=[dict(slot=i,guide=int(g),event=None)
          for i,g in enumerate(subdivision_guides(guide))]
    proposal=compare_search(src,z,guide,16000,rows,role=role,beats_per_bar=meter)
    assert proposal["scope"]=="search_only"
    assert abs(proposal["bpm"]-125)<.2
    assert np.max(np.abs(np.array(proposal["quarters"])-q)) < .008*16000
    assert proposal["better_quarter_coverage"]
    assert [r.get("frame") for r in proposal["rows"][::4]] == [
        int(v) if i not in omit else None for i,v in enumerate(q[:-1])]
    assert proposal["measured"]==[len(q)-1-len(omit),0,0,0]
    assert not any(r.get("event") for r in rows)


def test_no_refitting_a_correct_clock_sustain_or_silence():
    x,z,bad,good,_=evidence(4,"tail")
    assert propose_clock(x,z,good,16000,role="tail") is None
    assert propose_clock(x,np.zeros_like(z),bad,16000,role="tail") is None
    tone=np.sin(np.arange(len(x))*2*np.pi*64/16000)[:,None]*[.31,.24]
    assert propose_clock(tone,tone,bad,16000,role="tail") is None
    with pytest.raises(ValueError):
        propose_clock(x,z,bad,16000,role="bad")
    with pytest.raises(ValueError):
        compare_search(x,z,bad,16000,[],role="tail")
