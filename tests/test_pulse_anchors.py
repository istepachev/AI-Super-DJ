from copy import deepcopy

import pytest

from superdj.pulse_anchors import choose_anchor
from superdj.pulse_consensus import context_consensus


def _vote(values):
    clips = []
    for i, value in enumerate(values):
        rows = []
        for slot in range(4):
            frame = None if slot or value is None else value-i
            rows.append(dict(slot=slot, guide=10000+slot*6000-i, frame=frame,
                             event=None if frame is None else dict(offset=value-10000)))
        clips.append(dict(start=i, stop=40000+i, rows=rows))
    return context_consensus(clips, 48000)[0]


def test_no_guess_from_missing_attack_or_weak_corroboration():
    empty = _vote([None]*5)
    assert choose_anchor(empty, None, 48000)["frame"] is None
    assert choose_anchor(empty, 9910, 48000)["decision"] == "previous"
    weak = _vote([10100, 10102, 10102, None, None])
    assert choose_anchor(weak, None, 48000)["frame"] is None
    assert choose_anchor(weak, 9890, 48000)["frame"] == 9890


def test_tight_measurement_does_not_replace_fixed_points_or_another_hit():
    stable = _vote([10100, 10102, 10102, 10103, None])
    assert choose_anchor(stable, None, 48000)["decision"] == "recovered"
    assert choose_anchor(stable, 10102, 48000)["decision"] == "unchanged"
    assert choose_anchor(stable, 10001, 48000)["frame"] == 10102
    assert choose_anchor(stable, 10001, 48000, locked=True)["frame"] == 10001
    assert choose_anchor(stable, 9020, 48000) == dict(
        frame=9020, decision="two_fronts", competing=10102)


def test_reject_modified_and_unobserved_estimates():
    stable = _vote([10100, 10102, 10102, 10103, None])
    for key, bad in [("frame", 10000), ("votes", 1), ("span_samples", 0),
                     ("contexts", 2), ("frame", True)]:
        item = deepcopy(stable)
        item[key] = bad
        with pytest.raises(ValueError):
            choose_anchor(item, 10000, 48000)
    with pytest.raises(ValueError):
        choose_anchor(stable, None, 48000, locked=True)
