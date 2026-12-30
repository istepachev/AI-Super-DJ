"""Audit only. No detector vote is awarded for a repeatable stereo reading."""
from __future__ import annotations

import copy

import numpy as np
import pytest

from superdj import onset_margin as margin
from tools import review_contact_margin as bench
from tools import review_contact_invariance as audit


def _entry(k, frame, spread=0, method="tonal_corner"):
    return [k, [method, frame, frame-spread, frame+spread]]


def test_repeated_shift_keeps_absolute_time(monkeypatch):
    x = np.zeros((12000, 2), "float32")
    calls = []

    def spy(source, guide, width, prior, rate):
        assert source is x and width == 4800 and prior == 5600 and rate == 48000
        calls.append(guide)
        if guide < 6000:
            return dict(frame=4370, method="tonal_corner", trials=[4369, 4370, 4371])

    monkeypatch.setattr(margin, "recheck_contact", spy)
    m = margin.recheck_margin(x, 6000, 4800, 5600, 48000)
    assert calls == [5400, 6600, 5250, 6750, 5100, 6900]
    assert m["status"] == "source_only" and m["steps"] == [-4, -5, -6]
    assert m["frame"] == 4370 and m["offset"] == -1630 and m["bounds"] == [-1631, -1629]


def test_empty_no_retry_and_no_cross_cell_prior(monkeypatch):
    calls = []
    x = np.zeros((12000, 2), "float32")
    monkeypatch.setattr(margin, "recheck_contact", lambda *args: calls.append(args[1]))
    assert margin.recheck_margin(x, 6000, 4800, 8400, 48000) is None
    assert not calls
    assert margin.recheck_margin(x, 6000, 4800, None, 48000) is None
    assert calls == [5400, 6600]
    calls.clear()
    assert margin.recheck_margin(x, 6000, 4800, 8123, 48000) is None
    assert calls == [6600]


@pytest.mark.parametrize("entries,reason", [
    ([_entry(4, 800)], "unconfirmed"),
    ([_entry(4, 800), _entry(-5, 800)], "unconfirmed"),
    ([_entry(-4, 787), _entry(4, 800), _entry(5, 800)], "conflict"),
    ([_entry(4, 800), _entry(5, 800), _entry(-6, 800, method="low_body")], "conflict"),
    ([_entry(4, 800, 6), _entry(5, 801, 6)], "conflict"),
    ([_entry(4, 800, 6), _entry(5, 800, 6)], "source_only"),
    ([_entry(4, 2770), _entry(5, 2770)], "outside"),
    ([_entry(-4, -2398), _entry(-5, -2398)], "crosses_boundary"),
    ([_entry(4, 2424), _entry(5, 2424)], "crosses_boundary"),
    ([_entry(4, 2376), _entry(5, 2376)], "crosses_boundary"),
    ([_entry(4, 1000), _entry(5, 1000), _entry(-6, -2399)], "crosses_boundary"),
    ([_entry(4, 1000), _entry(5, 1000), _entry(-6, -2900)], "source_only"),
])
def test_one_consistent_clock_and_guarded_ownership(entries, reason):
    assert margin.assess(entries, 4800, None, 48000)["status"] == reason


@pytest.mark.parametrize("entries", [
    [_entry(4, 3000)], [_entry(4, -1800)], [_entry(7, 0)], [_entry(5, 0)],
    [_entry(4, 300), _entry(4, 300)], [_entry(4, 300), _entry(-4, 300)],
    [_entry(4, 300, 7)], [_entry(4, True)], [[4, ["test", 0, 1, 2]]],
])
def test_tampered_measurements(entries):
    with pytest.raises(ValueError):
        margin.assess(entries, 4800, None, 48000)


@pytest.mark.parametrize("prior,hit,truth,quiet,expected", [
    (20, 12, 0, True, "gain"), (12, 13, 0, True, "loss"),
    (None, 0, 0, False, "found"), (None, 50, 0, True, "unresolved"),
    (None, 0, None, True, "extra"), (None, 0, None, False, "ambient"),
    (16, 15, 0, False, "closer"), (0, 1, 0, False, "worse"),
    (-18, 18, 0, False, "equal"),
])
def test_diagnostics_do_not_filter_failures(prior, hit, truth, quiet, expected):
    assert bench._shadow(dict(expected=truth, original=prior), hit, quiet) == expected


def test_probe_with_real_contact_and_interventions(monkeypatch):
    x = np.zeros((15000, 2), "float32")
    x[5400] = [.5, 0]
    subject = {"id": "test", "sha256": "a"*64}
    panel = dict(panel="probe", selector=bench.evidence.build_id())
    controls = {"panel": "probe"}
    trial = dict(evidence="unchanged", first=-620, original=-620, expected=-600,
                 guide=6000, method=None, slot=2)
    contact = dict(trial, evidence="source_only", first=-600, method="tonal_corner")
    digest = bench.pcm_digest(x)

    def inputs(panel, controls):
        for row, kind, delta in [(trial, "shadow", 0), (contact, "fixed", -816),
                                 (contact, "silence", 0)]:
            yield subject, digest, 4800, row, kind, delta

    def detect(source, guide, width, prior, rate):
        i = int(np.argmax(source[:, 0]))
        if i and guide < 6000:
            assert prior+20 == i
            return dict(method="tonal_corner", frame=i, trials=[i, i])

    monkeypatch.setattr(bench, "_subjects", inputs)
    monkeypatch.setattr(audit, "score", lambda *a: {})
    monkeypatch.setattr(margin, "recheck_contact", detect)
    bank = bench.observations(panel, controls, lambda _: x)
    scores = bench.score(panel, controls, bank, detail=True)
    assert not scores["approved"] and scores["potential"] == {"gain": 1}
    assert scores["missed_interventions"] == {"fixed": {"same_sample": 1},
                                               "silence": {"rejected": 1}}
    for patch in (lambda d: d["items"].pop(), lambda d: d["items"].reverse(),
                  lambda d: d.update(inputs=[]), lambda d: d.update(selector=None),
                  lambda d: d["items"][0][1][0][1].__setitem__(0, "fake")):
        bad = copy.deepcopy(bank)
        patch(bad)
        with pytest.raises(ValueError):
            bench.score(panel, controls, bad)
    with pytest.raises(ValueError):
        bench.score(panel, dict(controls, addition=0), bank)
    with pytest.raises(ValueError):
        bench.observations(panel, controls, lambda _: -x)
    assert bench._one([bank], panel) == bank
    with pytest.raises(ValueError):
        bench._one([bank, bank], panel)
