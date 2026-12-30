"""Cross-window checks on exact native recording identity and guide."""
import pytest

from tools.review_overlapping_guides import _alternatives, _groups, compare, report


def test_recover_every_historical_conflict_including_partial_observations():
    obj = compare()
    assert obj["advisory_only"] and obj["replay"] is None
    assert obj["totals"] == dict(overlapping=31407, before=1461, after=1461,
                                 partial_before=333, partial_after=333,
                                 introduced=0, lost_observations=0)
    assert obj["recordings"]["before"] == 59
    assert obj["original"]["above_3ms"] == 294
    assert obj["recordings"]["before_above_3ms"] == 35
    assert obj["measurements_sha256"] == (
        "082a9ad7a00d75f0dc28b2d662782099596b5011910c829662a7b35aa7614bbe")


def test_alternative_is_a_listening_candidate_and_cannot_repair_a_slot():
    rows = [("a", 1, -24, -24), ("b", 5, 0, 0), ("c", 1, 3, 3)]
    def diagnose(items, extras):
        return report({("track", 200): items}, extras)["details"][0][4]
    proof = [["a", 1, 0, -4, 8]]
    assert diagnose(rows, []) == "disagreement"
    assert diagnose(rows, proof) == "unique"
    assert diagnose(rows, proof+[["a", 1, -1, -1, -1]]) == "ambiguous"
    assert diagnose(rows+[("d", 9, -1, None)], proof) == "incomplete"
    assert diagnose(rows+[("e", 2, 1, 1)], proof) == "subdivision_conflict"
    assert diagnose(rows, [["a", 1, -2, -10, -1]]) == "disagreement"
    assert rows[0][3] == -24


def test_signed_delta_in_full_range_and_control_integrity():
    rows = [("a", 0, -12, -12), ("b", 0, 0, 0), ("c", 0, None, 1)]
    groups = {("q", 55): rows}
    data = report(groups)
    assert data["totals"]["introduced"] == 1
    assert data["details"][0][2:4] == [12, 13]
    for extra in (["f", 0, 1, 1, 1], ["b", 0, 0, 2, 3], ["a", 0, 1, -5, 8]):
        with pytest.raises(ValueError):
            report(groups, [extra])
    row = dict(guide=36, secondary_onsets=[dict(frame=20, trials=[20, 20, 23])])
    probe = dict(tested=[], alarms=[])
    record = dict(rows=[row], length=75, controls=probe)
    assert not _alternatives(record, 0)
    probe["tested"] = [[0, 20, "waveform", "additional"]]
    assert _alternatives(record, 0) == [[-16, -16, -13]]
    probe["alarms"] = [[0, 20, "waveform", "additional", -24]]
    assert not _alternatives(record, 0)


def test_same_number_on_another_recording_or_an_adjacent_sample_is_separate():
    clocks = [dict(window=str(i), source_sha256=s, binding=str(i), guides=[t])
              for i, (s, t) in enumerate([("x", 12), ("y", 12), ("x", 13)])]
    bank = [dict(window=p["window"], binding=p["binding"], r16=[-4]) for p in clocks]
    run = [dict(binding=p["binding"], offsets=[-6]) for p in clocks]
    assert len(_groups(clocks, bank, run)) == 3
    with pytest.raises(ValueError):
        _groups(clocks, bank, run[::-1])
