"""A stable original can guide audition, never replace a missing vote."""

import numpy as np
import pytest

from superdj.pulse_recheck import remeasure, reference


def _probe(at=200, before=0, after=0):
    return dict(status="stable", frame=at, corroborating_frames=[at-before, at+after])


def _candidates(*times):
    return [[(n, n, n)] for n in times]


@pytest.mark.parametrize("rate", [32000, 44100, 48000, 96000])
def test_absolute_time_and_physical_translation(rate):
    with_offset = round(.4*rate)
    g = 97823+with_offset
    for offset in (0, round(.0005*rate), -round(.017*rate)):
        x = np.zeros((2*with_offset, 2), dtype="f4")
        x[with_offset+offset] = [.45, .73]
        probe = remeasure(x, g, rate, origin=97823)
        assert probe["status"] == "stable"
        assert probe["corroborating_frames"] == [g+offset, g+offset]
        assert [p["frame"] for p in probe["trials"]] == [g+offset]*5


def test_silence_and_truncation_are_not_ticks():
    x = np.zeros((38400, 2), dtype="f4")
    assert remeasure(x, 0, 48000)["status"] == "incomplete"
    detail = remeasure(x, len(x)//2, 48000)
    assert detail["status"] == "unconfirmed"
    assert detail["frame"] is None
    assert reference(detail, _candidates(200, 201), 48000)["status"] == "unconfirmed"


def test_competing_shift_cannot_be_outvoted(monkeypatch):
    stamps = iter((0, -24, 24, -816, 816))
    def competitors(x, guides, rate, mask):
        delta = next(stamps)
        return [None, dict(frame=guides[1]-delta+(13 if delta == 816 else 0),
                           reason="isolated_step")]
    monkeypatch.setattr("superdj.pulse_recheck.source_fronts", competitors)
    detail = remeasure(np.zeros((38400, 2), dtype="f4"), 19200, 48000)
    assert detail["status"] == "competing"
    assert detail["frame"] is None
    assert detail["span_samples"] == 13
    assert reference(detail, _candidates(19200, 19213), 48000)["frame"] is None


def test_every_window_is_required_and_only_the_combined_span_counts():
    assert reference(_probe(), _candidates(188, 212), 48000)["status"] == "ambiguous"
    assert reference(_probe(), [[(200, 200, 200), (201, 201, 201)], [(300, 300, 300)]],
                     48000)["status"] == "ambiguous"
    assert reference(_probe(), _candidates(187, 213), 48000)["status"] == "source_only"
    assert reference(_probe(), _candidates(200, 345), 48000)["status"] == "separate"
    assert reference(_probe(200, 1, 0), _candidates(200, 344), 48000)["status"] == "separate"
    assert reference(_probe(), [[], [(200, 200, 200)]], 48000)["status"] == "incomplete"
    cue = reference(_probe(), _candidates(212, 344), 48000)
    assert cue["status"] == "inspect" and cue["advisory_only"] is True
    assert cue["supporting_windows"] == [0] and cue["frame"] == 200
    assert cue["corroborating_frames"] == [200, 212]


def test_rejects_bad_rates_shapes_and_bounds():
    x = np.zeros((38400, 2), dtype="f4")
    for data, frame, rate in ((x, 0, 9000), (x, 0., 48000), (x[:, :1], 0, 48000),
                              (x, -1, 48000), (x, len(x), 48000)):
        with pytest.raises(ValueError):
            remeasure(data, frame, rate)
    with pytest.raises(ValueError):
        reference(_probe(200, 6, 7), _candidates(200, 220), 48000)
    with pytest.raises(ValueError):
        reference(_probe(), [[(200, 201, 202)], [(203, 203, 203)]], 48000)
