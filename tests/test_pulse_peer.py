"""An original-transient cross-check is independent of the vote count."""
import copy
import json

import numpy as np
import pytest

from superdj.pulse_peer import inspect_recurrences
from superdj.pulse_consensus import context_consensus


def make(meter=4, *, distinct=False, rate=48000):
    rng = np.random.default_rng(998673+meter)
    stamps = np.rint((.35+np.arange(12*meter)*.128)*rate).astype(int)
    a, b = 1, 4*meter+1
    x = rng.normal(0,.0001,(int(stamps[-1]+.3*rate),2))
    t = np.arange(round(.040*rate))/rate
    def wave():
        z = rng.normal(0,.26,(len(t),1))*[1.,-.7]
        z[0] = [.4,-.28]
        return z*np.exp(-42*t[:,None])
    v = wave()
    first, second = int(stamps[a]+83), int(stamps[b]-108)
    x[first:first+len(v)] += v
    x[second:second+len(v)] += wave() if distinct else v
    contexts = []
    for start, lag in enumerate((-57,-25,0,85,0)):
        rows = [dict(slot=i,guide=int(s)-start,event=None,frame=None) for i,s in enumerate(stamps)]
        for idx, frame in ((a,first),(b,second+lag)):
            rows[idx].update(event=dict(method="multiband", offset=frame-int(stamps[idx])),
                             frame=frame-start)
        contexts.append(dict(start=start,stop=len(x),rows=rows))
    return x,contexts,b,second


@pytest.mark.parametrize("meter", [3,4])
def test_witness_without_manufacturing_an_extra_vote(meter):
    x,contexts,j,truth = make(meter)
    before = copy.deepcopy(contexts)
    report = inspect_recurrences(x[4:],contexts,48000,origin=4,beats_per_bar=meter)
    item, = report["evidence"]
    assert item["slot"] == j and item["frame"] == truth
    assert len(item["observed"]) == 2 and item["spread_us"] <= 250
    assert len(item["peers"][0]["frames"]) == 6
    json.dumps(report, allow_nan=False)
    assert before == contexts
    assert context_consensus(contexts,48000,beats_per_bar=meter,max_span_us=250)[j]["frame"] is None


def test_reject_different_drums_and_unwitnessed_hypotheses():
    x,passes,j,_ = make(distinct=True)
    assert not inspect_recurrences(x,passes,48000)["evidence"]
    x,passes,j,_ = make()
    passes[4]["rows"][j].update(frame=None,event=None)
    assert not inspect_recurrences(x,passes,48000)["evidence"]


def test_preserve_manual_assignment_and_reject_duplicate_origins():
    x,passes,j,_ = make()
    passes[0]["rows"][j]["locked"] = True
    assert not inspect_recurrences(x,passes,48000)["evidence"]
    with pytest.raises(ValueError):
        inspect_recurrences(x,passes[:3]+[passes[0]],48000)
