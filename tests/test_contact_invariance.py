"""Intervention manifest integrity and independent coordinate tests."""
import copy

import numpy as np
import pytest

from tools import review_contact_invariance as audit


def test_physical_shift_and_moving_clock_are_distinct(monkeypatch):
    x = np.zeros((5200, 2), "float32")
    x[2050] = (1., -.1)
    x[-1] = (.1, 0)
    original = x.copy()
    seen = []

    def spy(stereo, guide, width, prior, rate):
        seen.append((guide, prior, np.count_nonzero(stereo)))
        assert np.argmax(stereo[:, 0]) == prior+23
        return dict(method="noise_edge", frame=prior+23)

    monkeypatch.setattr(audit, "recheck_contact", spy)
    assert audit._probe(x, 2100, 3001, 2027, "fixed", 816) == ["noise_edge", 766]
    assert audit._probe(x, 2100, 3001, 2027, "joint", 816) == ["noise_edge", -50]
    assert audit._probe(x, 2100, 3001, 2027, "joint", -816) == ["noise_edge", -50]
    assert seen == [(2100, 2843, 2), (2916, 2843, 2), (1284, 1211, 3)]
    np.testing.assert_array_equal(x, original)


def test_reversal_is_local_and_controls_do_not_mutate_audio(monkeypatch):
    x = np.arange(60, dtype="float32").reshape(30, 2)
    original = x.copy()
    tests = []

    def spy(stereo, guide, width, prior, rate):
        tests.append(stereo.copy())
        assert (guide, prior) == (10, None)

    monkeypatch.setattr(audit, "recheck_contact", spy)
    for k in ("swap", "flip", "half", "silence", "reverse"):
        assert audit._probe(x, 10, 10, None, k, 0) is None
    target = original.copy()
    target[6:15] = original[6:15][::-1]
    expected = [original[:, ::-1], -original, original*.5, original*0., target]
    for actual, want in zip(tests, expected, strict=True):
        np.testing.assert_array_equal(actual, want)
    np.testing.assert_array_equal(x, original)


def test_a_missed_probe_is_never_an_aligned_probe():
    row = dict(first=0, original=191, method="low_body")
    assert audit._verdict(None, 2001, row, "fixed", 816) == "prior_outside"
    assert audit._verdict(None, 2001, row, "fixed", -816) == "missing"
    assert audit._verdict(None, 2001, row, "joint", 816) == "missing"
    row.update(first=-250, original=None)
    assert audit._verdict(None, 2001, row, "fixed", -816) == "mark_outside"
    assert audit._verdict(["low_body", -238], 2001, row, "flip", 0) == "within_250us"
    assert audit._verdict(["low_body", -237], 2001, row, "flip", 0) == "displaced"
    assert audit._verdict(["low_body", -250], 2001, row, "reverse", 0) == "response"


def test_replay_rejects_relabelled_incomplete_or_foreign_interventions(monkeypatch):
    stereo = np.ones((12000, 2), np.float32)*.02
    panel = dict(panel="archive", selector=audit.evidence.build_id())
    ptr = dict(slot=7, guide=7000, original=-456, first=36, method="noise_rise")
    entry = (dict(id="sample"), audit.pcm_digest(stereo), 5001, ptr)
    monkeypatch.setattr(audit, "_inputs", lambda _: [entry])

    def record(x, guide, width, prior, kind, delta):
        if kind in {"silence", "reverse"}:
            return
        return ["noise_rise", 36+(delta if kind == "fixed" else 0)]

    monkeypatch.setattr(audit, "_probe", record)
    bank = audit.observations(panel, lambda _: stereo)
    assert audit.score(panel, bank)["counts"] == dict(baseline=1, same_sample=11, rejected=2)
    with pytest.raises(ValueError):
        audit.observations(panel, lambda _: stereo*.5)
    for patch in (lambda d: d["items"].pop(), lambda d: d["items"][0][1].pop(),
                  lambda d: d["items"][0][1][0].__setitem__(1, 37),
                  lambda d: d["items"][0][1][1].__setitem__(1, True),
                  lambda d: d["items"][0][0].__setitem__(1, "other"),
                  lambda d: d["probes"].reverse(), lambda d: d.update(selector="other")):
        bad = copy.deepcopy(bank)
        patch(bad)
        with pytest.raises(ValueError):
            audit.score(panel, bad)
