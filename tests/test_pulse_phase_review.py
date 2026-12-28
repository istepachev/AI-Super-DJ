import json

import pytest

from superdj.pulse_phase_review import compare_phases, review_phase


def samples(rate=48000, meter=4, drift=4, origin=19, part=0, count=10):
    quarter = rate//2
    g = [rate+i*quarter//4 for i in range(count*meter*4)]
    anchors = []
    for beat in range(0, count*meter, meter):
        i = 4*beat+part
        f = g[i]+drift*beat+origin
        anchors.append(dict(slot=i, model=3, guide=g[i], frame=f,
                            corroborating_frames=[f-1, f+1]))
    links = []
    for delta in [2, 4]:
        for first in range(count-delta):
            gap = delta*meter
            links.append(dict(first=first*meter, second=first*meter+gap,
                              guide_gap=gap*quarter, lags=[gap*drift]*4))
    return g, anchors, links


@pytest.mark.parametrize("rate,meter,drift,part", [(16000, 3, 5, 1),
                                                    (44100, 4, -4, 3),
                                                    (48000, 4, 7, 0)])
def test_exact_projections_exclude_edges(rate, meter, drift, part):
    g, hits, links = samples(rate, meter, drift, part=part)
    out = review_phase(g, hits, links, rate, beats_per_bar=meter)
    assert out["advisory_only"] and out["review_tempo"] and not out["conflicting_slots"]
    row, = out["patterns"]
    assert row["status"] == "review_pattern" and row["checked"] == len(hits)
    assert row["period_samples"] == rate//2+drift
    assert row["first_slot"] == part
    assert row["guide_frames"][-1] == hits[-1]["frame"]
    assert row["guide_frames"][0] == hits[0]["frame"]
    assert all(row["guide_frames"][z["slot"]-part] == z["frame"] for z in hits)
    assert json.loads(json.dumps(out, allow_nan=False)) == out


def test_same_period_different_instruments_remain_separate():
    g, mid, links = samples(origin=-640)
    _, side, _ = samples(origin=141)
    report = compare_phases(g, {"mid": mid, "side": side}, links, 48000, beats_per_bar=4)
    assert report["conflicting_slots"] == list(range(mid[-1]["slot"]+1))
    assert report["components"]["mid"]["patterns"][0]["guide_frames"][0] == mid[0]["frame"]
    assert report["components"]["side"]["patterns"][0]["guide_frames"][0] == side[0]["frame"]
    side = samples(origin=-638)[1]
    result = compare_phases(g, {"left": mid, "right": side}, links, 48000, beats_per_bar=4)
    assert result["review_tempo"] and not result["conflicting_slots"]


def test_no_phase_guess_from_one_cue_or_one_disjoint_fold():
    g, hits, links = samples()
    for part, steps in ((hits[:5], links), (hits, []), ([], links),
                        (hits, [q for q in links if q["first"]%8 == 0])):
        out = review_phase(g, part, steps, 48000, beats_per_bar=4)
        assert not out["review_tempo"]
    sparse = [q for q in hits if q["slot"]%32 == 0]
    assert not review_phase(g, sparse, links, 48000, beats_per_bar=4)["review_tempo"]


def test_holding_out_one_class_removes_its_own_interval_evidence():
    g, hits, links = samples(count=18)
    hits = hits[:1]+hits[2:]
    # The independent period diagnostic has enough data in both folds.
    # But every retained pair touches a bar we must hold out in one test.
    reduced = [z for z in links if z["first"] in (0, 12)]
    report = review_phase(g, hits, reduced, 48000, beats_per_bar=4)
    assert report["spacing"] == "drift"
    assert report["patterns"][0]["status"] == "insufficient_disjoint_evidence"
    assert not report["review_tempo"]


def test_spacing_and_texture_cannot_override_one_another():
    g, hits, links = samples(drift=4)
    for wrong, status in [(-4, "opposite_direction"), (0, "no_joint_drift"),
                          (5, "phase_disagreement")]:
        _, alternate, _ = samples(drift=wrong)
        result = review_phase(g, alternate, links, 48000, beats_per_bar=4)
        assert result["patterns"][0]["status"] == status
        assert not result["review_tempo"]


def test_mixed_inputs_unverified_lags_and_invalid_clocks_are_refused():
    g, hits, links = samples()
    for bad in [dict(first=-1), dict(first=4), dict(lags=[1., 1, 1, 1]),
                dict(guide_gap=7), dict(lags=[0, 0, 0, 13]), dict(corroboration=[3]*4)]:
        with pytest.raises(ValueError):
            review_phase(g, hits, [dict(links[0], **bad)], 48000, beats_per_bar=4)
    with pytest.raises(ValueError):
        review_phase(g, hits, links+links, 48000, beats_per_bar=4)
    for clock in (g[:-1], g[::-1], [t+1 for t in g], None):
        with pytest.raises(ValueError):
            review_phase(clock, hits, links, 48000, beats_per_bar=4)
    with pytest.raises(ValueError):
        compare_phases(g, {"left": hits}, links, 48000, beats_per_bar=4)
