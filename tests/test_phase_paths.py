"""Cross-bar closure is a timing constraint. It does not label a source."""
from copy import deepcopy
import gzip

import pytest

from superdj import attack_phase_paths as paths
from tools import review_phase_paths as bench


def _link(i, j, lag):
    probe = dict(lags=[lag]*6, min_peak=.08, min_z=8., min_gap_sigma=4.)
    moved = [[sign, shift, [lag+sign*shift]*6]
             for sign in (-1, 1) for shift in (-816, 816, -24, 24)]
    controls = dict(displaced=moved, passed=True, bounds=[lag, lag], failed_shifts=[],
                    reversed_match=False, surrogate_match=False)
    return dict(first=i, second=j, guide_gap=(j-i)*20400, lag=lag, status="local",
                centre=probe, before=None, after=None, controls=controls)


def _clock(meter=4, drift=0):
    guides = [k*20400 for k in range(meter*3)]
    known = [None]*len(guides)
    known[meter], known[2*meter] = 33, 39
    links = [_link(0, meter, 5), _link(0, 2*meter, 11), _link(meter, 2*meter, 6+drift)]
    report = dict(links=links, verified_controls=True, advisory_only=True, examined=3)
    return guides, known, report, 48000, meter


@pytest.mark.parametrize("meter", [3, 4])
def test_measured_closure_cannot_create_an_attack_or_borrow_its_label(meter):
    args = _clock(meter)
    before = deepcopy(args)
    result = paths.compare(*args)
    assert args == before
    assert result["advisory_only"] and not result["playback_changed"] and not result["cleared"]
    row = result["rows"][0]
    assert row["status"] == "relative_only"
    assert row["bounds"] == [28, 28] and row["closed"] == [meter, 2*meter]
    assert row["donors"] == [[meter, 28, 28], [2*meter, 28, 28]]
    # Changing the answer for the location under test cannot alter its prediction.
    args[1][0] = 707
    assert paths.compare(*args)["rows"][0] == row
    args[1][2*meter] = 84
    assert paths.compare(*args)["rows"][0]["status"] == "conflicting_donors"


def test_cutoffs_cover_all_paths_and_do_not_average_two_favourable_directions():
    exact = paths.compare(*_clock(drift=6))["rows"][0]
    assert exact["bounds"] == [22, 34] and exact["status"] == "relative_only"
    close = paths.compare(*_clock(drift=7))["rows"][0]
    assert close["bounds"] == [21, 35] and close["status"] == "conflicting_donors"
    args = _clock(drift=13)
    args[1][8] = None
    conflict = paths.compare(*args)["rows"][0]
    assert conflict["conflict"] == [4, 8] and conflict["status"] != "relative_only"
    args = _clock()
    args[2]["links"].pop()
    assert paths.compare(*args)["rows"][0]["status"] == "insufficient_bars"


@pytest.mark.parametrize("name", ["offset", "guide", "controls", "competitor", "direction",
                                   "null", "guide_gap", "verified", "span", "reverse", "role"])
def test_corrupt_or_unconfirmed_measurements_fail(name):
    args = _clock()
    first = args[2]["links"][0]
    checks = first["controls"]
    if name == "offset":
        first["lag"] += 1
    elif name == "guide":
        args[0][0] = 20400
    elif name == "controls":
        del checks["displaced"][3]
    elif name == "competitor":
        first["centre"]["min_gap_sigma"] = 1.1999999
    elif name == "direction":
        checks["displaced"][0][0] = 1
    elif name == "null":
        checks["surrogate_match"] = True
    elif name == "guide_gap":
        first["guide_gap"] += 1
    elif name == "verified":
        args[2]["verified_controls"] = False
    elif name == "span":
        checks["bounds"][1] += 1
    elif name == "reverse":
        checks["reversed_match"] = True
    else:
        first["status"] = "continuous"
    with pytest.raises(ValueError):
        paths.compare(*args)


def test_failed_shift_is_retained_and_not_used():
    args = _clock()
    first = args[2]["links"][0]
    first.update(status="not_repeated", lag=None)
    ctrl = first["controls"]
    ctrl["displaced"][0][-1] = []
    ctrl.update(failed_shifts=[[-1, -816]], passed=False)
    result = paths.compare(*args)
    assert result["edges"]["not_repeated"] == 1
    assert result["rows"][0]["direct"] == 1
    assert result["rows"][0]["status"] == "insufficient_bars"


def test_checksum_is_checked_before_scoring(tmp_path):
    p = tmp_path / "paths.json.gz"
    p.write_bytes(gzip.compress(b"{}"))
    with pytest.raises(ValueError):
        bench.read_bank(p)


def test_eight_sources_exact_bounds_and_held_out_prediction():
    bank = bench.read_bank()
    score = bench.score(bank, detail=True)
    assert score["advisory_only"] and not score["cleared"] and not score["playback_changed"]
    assert score["edges"] == dict(examined=3968, full_span=1709, conflict=220, continuous=251,
                                  local=1458, not_repeated=648)
    assert len(score["details"]) == 384
    assert score["groups"]["unresolved"] == dict(positions=33, no_donor=22, direct=14, closed=11,
                                                   conflict=0, conflicting_donors=9, insufficient_bars=2)
    assert score["groups"]["known"] == dict(positions=297, no_donor=50, direct=252, closed=206,
                                              conflict=40, conflicting_donors=188, relative_only=27,
                                              within_250us=26, within_3ms=1, insufficient_bars=32)
    rows = {(v["key"], v["quarter"]): v for v in score["details"]}
    # A stable three-bar correspondence is not a shared kick offset.
    target = rows["orig4B", 10]
    assert target["other_bars"] == 3 and not target["conflict"]
    assert target["donors"] == [[21, 691, 693], [23, 871, 873], [25, 708, 710], [29, 650, 653]]
    assert target["status"] == "conflicting_donors" and target["bounds"] == [650, 873]
    assert rows["orig2B", 12]["bounds"] == [605, 757]
    held_out = rows["orig1B", 59]
    assert held_out["status"] == "relative_only"
    assert held_out["observed"] == 99 and held_out["bounds"] == [0, 8]
    bank["recordings"][0][2]["examined"] -= 1
    with pytest.raises(ValueError, match="Incomplete"):
        bench.score(bank)
