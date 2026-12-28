"""Compare source positions without counting overlapping excerpts as new tracks."""
import pytest

from tools import compare_pulse_windows as audit


def test_original_windows_position_by_position():
    bank = audit.read_bank()
    assert all(len(w["r7"]) == len(w["r16"]) and len(w["r7"]) % (4*w["meter"]) == 0 for w in bank)
    assert len({w["window"] for w in bank}) == len({w["binding"] for w in bank}) == len(bank) == 1705
    result = audit.compare(bank)
    assert result["tracks"] == 227 and result["requires_review"]
    assert [p["old"] for p in result["parts"]] == [51971, 26289, 43531, 30216]
    assert [p["new"] for p in result["parts"]] == [52277, 27098, 44073, 30897]
    assert all(p["positions"] == 59821 for p in result["parts"])
    t = result["total"]
    assert (t["old"], t["new"], t["added"], t["lost"]) == (152007, 154345, 2338, 0)
    assert (t["empty"], t["exact"], t["near"], t["moved"], t["over_3ms"]) == (
        84939, 134502, 2052, 15453, 69)
    three = [w for w in bank if w["meter"] == 3]
    assert len(three) == 8 and sum(len(w["r16"]) for w in three) == 837 * 4
    assert sum(t is not None for w in three for t in w["r16"][::4]) == 703
    identical = [dict(binding=w["binding"], offsets=w["r16"]) for w in reversed(bank)]
    assert not audit.compare(bank, identical)["requires_review"]


def test_absolute_clock_round_trip_and_independent_losses():
    ticks = [1000+i*6000 for i in range(12)]
    row = audit.measurement("a"*64, 3, "tail", ticks, [ticks[0], None, *ticks[2:]])
    window = dict(window="w", track=1, family="example", binding=row["binding"], r16=row["offsets"])
    assert not audit.compare([window], [row])["requires_review"]
    changed = dict(row, offsets=[None, 0, 1, -12, -13, 145, *([0]*6)])
    report = audit.compare([window], [changed], details=True)
    t = report["total"]
    assert t["old"] == t["new"] and report["requires_review"]
    assert (t["lost"], t["added"], t["near"], t["moved"], t["over_3ms"]) == (1, 1, 2, 2, 1)
    assert [r["slot"] for r in report["changed"]] == list(range(6))
    bad = audit.measurement("a"*64, 3, "head", ticks, ticks)
    for candidate in ([], [row, row], [bad], [dict(row, offsets=[False]*12)], [dict(row, offsets=[1])]):
        with pytest.raises(ValueError):
            audit.compare([window], candidate)
    for invalid in (ticks[1:], [0]*12, [False]+ticks[1:]):
        with pytest.raises(ValueError):
            audit.measurement("a"*64, 3, "tail", invalid, invalid)
