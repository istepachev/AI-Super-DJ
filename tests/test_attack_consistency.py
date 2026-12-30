import copy
import gzip
import hashlib
import json

import numpy as np
import pytest

from superdj import attack_consistency as ac
from tools import review_replay_disputes as review


RATE = 48000
G = 32000


def trials(time=-51):
    s = (0, -24, 24, -816, 816)
    return [[move, [[d, time+move, "waveform"] for d in s]] for move in s]


def windows(checked=True):
    return [[(G-51, G-55, G-50, checked)], [(G+45, G+45, G+46, True)]]


def test_stereo_references_never_supply_missing_primary_or_an_unmeasured_control():
    t = trials()
    owned = ac.decide(t, G, RATE, windows())
    assert owned["status"] == "controlled" and owned["n"] == 25
    assert owned["checked"] == owned["supporting"] == [0] and owned["frame"] == G-51
    assert owned["advisory_only"]
    bare = ac.decide(t, G, RATE, windows(False))
    assert bare["status"] == "stereo_only" and not bare["checked"]
    assert ac.decide(t, G, RATE, [windows()[0], []])["status"] == "incomplete"
    far = [windows()[0], [(G+94, G+94, G+94, True)]]
    assert ac.decide(t, G, RATE, far)["status"] == "separate"
    ambiguous = [windows()[0]+[(G-52, G-52, G-52, True)], windows()[1]]
    assert ac.decide(t, G, RATE, ambiguous)["status"] == "ambiguous"


def test_whole_span_includes_all_translations_and_the_observed_support():
    t = trials()
    t[2][1][1][1] += 12
    # The span across all moved waveform probes is exactly at the limit.
    # The candidate's -55 guard falls outside that same span.
    assert ac.decide(t, G, RATE, windows())["status"] == "source_only"
    w = [[(G-51, G-51, G-51, True)], windows()[1]]
    assert ac.decide(t, G, RATE, w)["status"] == "controlled"
    t[4][1][2][1] -= 1
    assert ac.decide(t, G, RATE, w)["status"] == "inconsistent"


def test_repeated_guide_lock_or_partial_measurements_cannot_pass():
    t = trials()
    t[1][1][2][1] += 12
    assert ac.decide(t, G, RATE, windows())["status"] == "stationary"
    t[1][1][2][1] = None
    assert ac.decide(t, G, RATE, windows())["missing"] == 1
    t[1][1] = []
    assert ac.decide(t, G, RATE, windows())["status"] == "edge"
    t = trials()
    t[0][1][0][1] += 13
    assert ac.decide(t, G, RATE, windows())["status"] == "competing"
    t[1][1][1][0] = 0
    with pytest.raises(ValueError):
        ac.decide(t, G, RATE, windows())
    with pytest.raises(ValueError):
        ac.decide(trials()[:-1], G, RATE, windows())
    with pytest.raises(ValueError):
        ac.decide(trials(), G, RATE, [[(G, G, G, 1)], windows()[1]])


def test_native_stereo_translation_orientation_and_excerpt_origin(monkeypatch):
    x = np.zeros((2*G, 2), dtype="f4")
    x[G-51, 1] = 1

    def detect(y, frame, rate):
        p = int(np.argmax(y[:, 1]))
        assert p and rate == RATE and len(y) == 2*frame
        return dict(trials=[dict(frame=p, shift=k, method="waveform")
                            for k in (0, -24, 24, -816, 816)])

    monkeypatch.setattr(ac, "remeasure", detect)
    assert ac.measure(x[359:], G, RATE, origin=359) == trials()
    assert ac.measure(x, 0, RATE)[0] == [0, []]
    with pytest.raises(ValueError):
        ac.measure(x[:, 0], G, RATE)
    with pytest.raises(ValueError):
        ac.measure(x, 9.5, RATE)


def test_secondary_proof_cannot_be_borrowed_by_the_primary():
    row = dict(frame=200, event=dict(proof=dict(action="sweep", frame=200)))
    r = dict(rows=[row], controls=dict(tested=[[0, 200, "waveform", "additional"]],
                                        alarms=[]))
    assert not review._primary(r, 0)
    r["controls"]["tested"].append([0, 200, "waveform", "sweep"])
    assert review._primary(r, 0)
    r["controls"]["alarms"].append([0, 200, "waveform", "sweep", 24])
    assert not review._primary(r, 0)
    r["controls"]["alarms"].clear()
    row["event"]["proof"] = [dict(action="sweep", frame=200)]
    assert not review._primary(r, 0)


def test_offline_rescore_binds_the_subset_and_keeps_conflicts():
    row = ["s", G, 4, 96, "disagreement",
           [["a", 16, -55, -51], ["b", 20, -51, 45]]]
    overlap = dict(additional=[], details=[row], replay="test", measurements_sha256="q")
    data = dict(schema=review.SCHEMA, rate=RATE, overlap="q", replay="test",
                records=[[review._entry_key(row), [True, False], trials()]])
    result = review.score(data, overlap, details=True)
    assert result["statuses"]["introduced"] == {"controlled": 1}
    assert result["details"][0]["frame"] == G-51
    assert result["groups"] == {"disagreement": 1}
    for bad in ([], [False], ["yes", False]):
        changed = copy.deepcopy(data)
        changed["records"][0][1] = bad
        with pytest.raises(ValueError):
            review.score(changed, overlap)
    data["records"][0][0] = "unbound"
    with pytest.raises(ValueError):
        review.score(data, overlap)


def test_replay_disputes_have_every_signed_observation():
    raw = gzip.decompress((review.ROOT/"pulse-disputes-v1.json.gz").read_bytes())
    assert hashlib.sha256(raw).hexdigest() == (
        "a65c6cc407bcc9f53944b82c7db32e50d4cc5c60cbce84be279115d570e61123")
    _, overlap = review.frozen()
    result = review.score(json.loads(raw), overlap, details=True)
    assert result["counts"] == {"cells": 1516, "found": 26547, "unobserved": 11353, "boundary": 0}
    assert result["groups"] == dict(disagreement=1301, incomplete=68, now_consistent=20, unique=127)
    statuses = result["statuses"]
    assert statuses["disagreement"] == dict(ambiguous=12, competing=76, controlled=210,
        inconsistent=71, separate=7, source_only=281, stationary=2, stereo_only=138, unobserved=504)
    assert statuses["introduced"] == dict(competing=4, controlled=2, inconsistent=5, source_only=13,
                                         stereo_only=20, unobserved=11)
    assert statuses["all"]["controlled"] == 294
    for row in result["details"]:
        assert row["advisory_only"]
        if row["frame"] is not None:
            assert row["n"] == 25 and row["span"][1]-row["span"][0] <= 12
            assert row["supporting"] and row["category"] != "incomplete"
            assert bool(row["checked"]) == (row["status"] == "controlled")
