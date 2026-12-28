from copy import deepcopy

import numpy as np
import pytest

from superdj.pulse_layer import _settled, possible, refine
from superdj.pulse_reconcile import merge_observations, reconcile
from superdj.pulse_spatial import local_fits, source_fronts


def burst(rate, crop=0, seed=301):
    """Previous edge sits under a short burst in a changing stereo field."""
    rng = np.random.default_rng(seed)
    guides = np.rint(rate*np.array([.15, .252, .353, .455])).astype(int)
    start = int(guides[1]-round(.014*rate))
    seconds = np.arange(round(.61*rate))/rate
    tone = .026*np.sin(2*np.pi*131*seconds)+.019*np.sin(2*np.pi*307*seconds)
    x = tone[:, None]*[1., .42]+rng.normal(0, .00091, (len(seconds), 2))
    y = rng.normal(0, .00061, x.shape)
    s = np.arange(round(.051*rate))/rate
    wave = .18*rng.normal(0, .6, len(s))*np.exp(-s/.018)*np.minimum(1, (s+1/rate)/.00035)
    x[start:start+len(s)] += wave[:, None]*[.9, -.97]
    y[start:start+len(s)] += wave[:, None]*[1., -.93]
    rows = [dict(guide=int(t), slot=i, frame=None, reason="unverified", event=None) for i, t in enumerate(guides)]
    early = start-round(.00048*rate)
    rows[1].update(frame=early, reason="noise_change",
                   event=dict(method="noise_change", prior_frame=start+round(.00025*rate),
                              offset=early-int(guides[1])))
    return x.astype("float32"), y[crop:].astype("float32"), rows, start


@pytest.mark.parametrize("rate", [44100, 48000])
@pytest.mark.parametrize("crop", [0, 913])
def test_local_source_time_with_cropped_stem(rate, crop):
    x, y, rows, t = burst(rate, crop)
    before = deepcopy(rows)
    with local_fits():
        result = reconcile(x, y, rows, rate, drum_start=crop)
    assert rows == before
    hit = result[1]
    assert abs(hit["frame"]-t) <= 2
    assert hit["guide"] != hit["frame"]
    assert hit["frame"] == hit["guide"]+hit["event"]["offset"]
    assert hit["event"]["prior"] == rows[1]["event"]
    proof = hit["event"]["proof"]
    assert proof["action"] == "isolated_rise"
    assert proof["validation"]["broadband_delay"]["lag"] == 0
    assert max(abs(j-t) for j in proof["source_trials"]+proof["trials"]) <= 2
    assert all(result[i]["frame"] is None for i in [0, 2, 3])
    assert merge_observations(result, [proof], rate) == result


@pytest.mark.parametrize("lag", [-816, -48, -13, 13, 48, 816])
def test_no_pull_from_shifted_layer(lag):
    rate = 48000
    x, y, rows, t = burst(rate)
    g = np.array([p["guide"] for p in rows])
    with local_fits():
        none = np.zeros(len(rows), dtype=bool)
        raw = source_fronts(x, g, rate)
        assert not refine(x, np.roll(y, lag, axis=0), g, rate, 0,
                          rows, raw, [{}]*len(rows), none, [])


def test_trigger_disagreement_at_strict_limit():
    row = dict(event=dict(prior_frame=10012))
    assert _settled(row, 10000, 9996, 48000)
    row["event"]["prior_frame"] += 1
    assert not _settled(row, 10000, 9996, 48000)
    row["event"].clear()
    assert not _settled(row, 10000, 9992, 48000)


@pytest.mark.parametrize("flag", [
    "locked", "manual", "close_pair", "clipped", "chirp_fit", "physical_start", "proof"
])
def test_prior_evidence_protected(flag):
    row = dict(event=dict(method="common_edge"), reason="common_edge", frame=5100)
    assert possible(row)
    assert not possible(dict(row, **{flag: True}))
    assert not possible(dict(row, bass_body={"region": 5200}))
    row["event"][flag] = True
    assert not possible(row)


def test_early_halo_cannot_replace_the_original(monkeypatch):
    from superdj import pulse_layer

    rate = 48000
    x, y, rows, t = burst(rate)
    g = np.array([p["guide"] for p in rows])
    rows[1]["frame"] = t
    raw = [{} for _ in rows]
    raw[1] = dict(frame=t, reason="noise", evidence={})
    early = [dict(p) for p in raw]
    early[1] = dict(frame=t-15, reason="noise", evidence=dict(level=10001, innovation=400))

    # Simulate a stable pre-echo passing every layer-specific quality check.
    monkeypatch.setattr(pulse_layer, "isolated_attack", lambda *_: True)
    monkeypatch.setattr(pulse_layer, "stable_source",
                        lambda x, g, rate, where: {j: [s]*3 for j, s in where.items()})
    monkeypatch.setattr(pulse_layer, "_verify", lambda *args: dict(method="waveform"))
    mask = np.array([False, True, False, False])
    before = dict(slot=1, action="refinement", frame=t)
    assert refine(x, y, g, rate, 0, rows, raw, early, mask, [before]) == [before]



def test_new_source_time_survives_late_leakage(monkeypatch):
    from superdj import pulse_layer

    rate = 48000
    x, y, rows, t = burst(rate)
    g = np.array([p["guide"] for p in rows])
    rows[1].update(frame=None, event=None, reason="unverified")
    orig = dict(slot=1, action="new", timing_reference="original", frame=t)
    raw = [{} for _ in rows]
    raw[1] = dict(frame=t, reason="spectrum")
    mask = np.array([False, True, False, False])
    monkeypatch.setattr(pulse_layer, "timing_checks", lambda *args: [
        dict(slot=1, frame=t+17, source_trials=[t]*3)])
    monkeypatch.setattr(pulse_layer, "clean_floor", lambda *_: False)
    assert refine(x, y, g, rate, 0, rows, raw, [{}]*4, mask, [orig]) == [orig]
