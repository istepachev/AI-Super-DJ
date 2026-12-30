"""Source-only ordering is separate from the final timing guards."""
from copy import deepcopy
import json

import pytest

from superdj.pulse_risk import inspection_order


def example(n):
    mapping = [dict(beat=i, source_seconds=45.+i*.501, output_seconds=100.+i*.5)
               for i in range(n+1)]
    events = [dict(beat=i, source_seconds=45.+i*.501, offset_seconds=0.) for i in range(1, n)]
    events[n//2-1].update(offset_seconds=-.0062, source_seconds=45.+n//2*.501-.0062)
    src = dict(events=events, native_mixture_reference=dict(
        initial_front_required_beats=[n//2], canonical_primary_required_beats=[n//2],
        visibility=dict(initial_front=[dict(beat=n//2, native_reference_delay_seconds=-.006,
                                            alternative_peak_margin=.003)])))
    return src, mapping


@pytest.mark.parametrize("beats", [3, 4, 12, 16, 24, 32, 63, 64, 128])
def test_order_bounded_unique_and_does_not_consult_rendered_audio(beats):
    src, mapping = example(beats)
    saved = deepcopy((src, mapping))
    bass = {"mixture": {beats//2}, "estimate": set()}
    result = inspection_order(src, mapping, bass)
    assert (src, mapping) == saved
    assert result["total_beats"] == beats-1
    assert result["advisory_only"] and not result["output_measured"]
    assert result["source_only"]
    selected = result["inspect_first"]
    assert len(set(selected)) == len(selected) == (beats+2)//4
    assert all(1 <= i < beats for i in selected)
    assert beats//2 in selected
    complete = result["complete_inspection"]
    stages = complete["stages"]
    assert complete["advisory_only"] and not complete["output_measured"]
    assert complete["all_beats_required"] and stages["first"] == selected
    assert complete["order"] == [i for stage in stages.values() for i in stage]
    assert sorted(complete["order"]) == list(range(1, beats))
    assert not set(stages["remaining"]) & set(selected)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    src["post_render_transient_audit"] = {"final": {"measured": [{"beat": 1}]}}
    for j, event in enumerate(src["events"]):
        event.update(delay_seconds=1., observed_seconds=-20., output_seconds=j+5.)
    src["events"].reverse()
    assert inspection_order(src, mapping, bass) == result


def test_unknown_clock_or_unknown_attacks_get_no_ranking():
    src, mapping = example(32)
    assert inspection_order({}, mapping, {}) is None
    assert inspection_order(src, [], {}) is None
    assert inspection_order(src, [dict(beat=i) for i in range(33)], {}) is None
    for bad in (float("nan"), 100., None, True, "unknown"):
        alternative = deepcopy(mapping)
        alternative[8]["output_seconds"] = bad
        assert inspection_order(src, alternative, {}) is None
    src["events"].append(src["events"][0])
    assert inspection_order(src, mapping, {}) is None
