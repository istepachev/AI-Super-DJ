"""Neutral and negative re-detections stay separate from the generic check."""
import copy
from collections import Counter

import numpy as np
import pytest

from superdj import attack_controls, pulse_doublet
from tools import review_archive_controls as audit
from test_pulse_doublet import collision


def example(rate, kind="noise", lag=0.):
    x, y, p, q = collision(rate, kind, lag)
    guides = np.asarray([p+int(round(s*rate)) for s in (-.072, 0, .072, .144)])
    rows = [dict(slot=i, frame=None, reason="low_drum_energy", guide=int(g))
            for i, g in enumerate(guides)]
    rows[1].update(frame=p, event={"offset": 0}, reason="multiband")
    proof, = pulse_doublet.additional(x, y, guides, rate, 0, rows, [{} for _ in rows], [])
    rows[1]["secondary_onsets"] = [proof]
    return x, y, rows


def request(rows):
    p, = rows[1]["secondary_onsets"]
    key = [1, p["frame"], "noise_burst", "additional"]
    return dict(rows=rows, controls=dict(tested=[], unscored=[key+["evidence"]], alarms=[]),
                result=dict(offsets=[None, 0, None, None]))


@pytest.mark.parametrize("rate", [44100, 48000, 96000])
def test_repeat_detector_and_recognize_wrong_reference(rate):
    x, y, rows = example(rate)
    before = copy.deepcopy(rows)
    result = attack_controls.inspect(x, y, rows, rate)
    proof, = result["supplement"]
    assert rows == before
    assert proof["passed"] and result["advisory_only"]
    trials = proof["trials"]
    assert [z[0] for z in trials] == [round(t*rate) for t in (0, -.017, .017, -.0005, .0005)]
    assert trials[0][1]["frame"] == rows[1]["secondary_onsets"][0]["frame"]
    assert all(v is None for shift, v in trials[1:])
    rows[1]["secondary_onsets"][0]["frame"] += 1
    bad, = attack_controls.inspect(x, y, rows, rate)["supplement"]
    assert not bad["passed"] and bad["status"] == "different_reference"
    assert bad["trials"] == trials


def test_decoy_that_recovers_a_real_time_is_reported():
    rate = 48000
    x, _, rows = example(rate)
    y = collision(rate, "noise", .0005)[1]
    result = attack_controls.inspect(x, y, rows, rate)
    proof, = result["supplement"]
    assert proof["status"] == "different_reference"
    assert proof["trials"][0][1] is None
    assert proof["trials"][-1][1]["frame"] == proof["frame"]
    req = audit._requests([None, 0, None, None], request(rows))
    tally = audit.summary([("w0001", audit._check(result, req), req)])
    assert tally["counts"]["displaced_matches"] == 1
    assert tally["counts"]["generic_evidence"] == 1
    assert "verified_after_omission" not in tally["counts"]


def test_all_specialist_proofs_even_when_generic_passed():
    x, y, rows = example(48000)
    record = request(rows)
    req = audit._requests([None, 0, 0, None], record)
    assert req["changes"] == [[2, 0, None]]
    record["controls"]["tested"] = [record["controls"]["unscored"].pop()[:4]]
    scored = audit._requests([None, 144, None, None], record)
    assert not scored["changes"]
    moved = audit._requests([None, -145, None, None], record)
    assert moved["changes"] == [[1, -145, 0]]
    assert req["proofs"][0][:-1] == scored["proofs"][0][:-1]
    assert scored["proofs"][0][-1] == "tested"
    assert audit._requests([None, 0, None, None], record) == scored
    result = attack_controls.inspect(x, y, rows, 48000, investigate=[2])
    tally = audit.summary([("w0001", audit._check(result, req), req)])
    assert tally["counts"]["verified_after_omission"] == 1
    assert tally["counts"]["generic_evidence"] == 1
    assert tally["counts"]["displaced_trials"] == 4 and tally["counts"]["lost"] == 1
    assert tally["statuses"] == Counter(verified=1)
    assert len(tally["prior_changes"]) == 1
    with pytest.raises(ValueError):
        audit._check(result, moved)
    result["supplement"][0]["trials"][1][1] = result["supplement"][0]["trials"][0][1]
    with pytest.raises(ValueError):
        audit._check(result, req)


def test_refuse_alias_unbound_seed_wrong_clocks_or_missing_generic_control():
    x, y, rows = example(48000)
    for layer in (x, x.copy(), y[:-1]):
        with pytest.raises(ValueError):
            attack_controls.inspect(x, layer, rows, 48000)
    with pytest.raises(ValueError):
        attack_controls.inspect(x, y, rows, 48000, investigate=[-1])
    record = request(rows)
    record["controls"]["unscored"] = []
    with pytest.raises(ValueError):
        audit._requests([None]*4, record)
    proof, = rows[1]["secondary_onsets"]
    proof["prior_frame"] = False
    with pytest.raises(ValueError):
        attack_controls.inspect(x, y, rows, 48000)
    proof["prior_frame"] = 400
    item, = attack_controls.inspect(x, y, rows, 48000)["supplement"]
    assert item["status"] == "edge" and not item["trials"] and not item["passed"]
