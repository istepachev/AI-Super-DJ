"""Short recurring transients remain diagnostic even when all shifts pass."""
import copy

import numpy as np
import pytest

from superdj import attack_short_match as short
from tools import review_short_contacts as cli


def _copy(rate=48000, offset=-240):
    rng = np.random.default_rng(108)
    x = rng.normal(size=(rate, 2))*1.e-4
    q, ref = rate//2, rate*3//4
    shape = rng.normal(size=(round(.011*rate), 2))*.08
    for t in (q+offset, ref):
        x[t:t+len(shape)] += shape
    return x, q, round(.135*rate), ref, rate


@pytest.mark.parametrize("rate", [32000, 44100, 48000, 96000])
@pytest.mark.parametrize("offset", [-777, 0, 211])
def test_unbiased_subdivision_clock(rate, offset):
    x, clock, width, reference, _ = _copy(rate, offset)
    before = x.copy()
    record = short.observe(x, clock, width, reference, rate)
    assert np.array_equal(before, x)
    assert short.verify(record, width, rate) == dict(
        status="repeated", offset=offset, bounds=[offset, offset], failed=[])


def test_partial_is_a_veto_not_a_new_approval():
    one = dict(status="repeated", offset=51, bounds=[50, 52])
    other = dict(status="partial", offset=65)
    assert short.arbitrate([one], 48000)["status"] == "recurrent_contact"
    assert short.arbitrate([other], 48000)["status"] == "incomplete"
    for pair in ([one, other], [other, one]):
        assert short.arbitrate(pair, 48000) == dict(status="conflict", bounds=[50, 65])


def test_reversed_audio_silence_duplicates_and_edges():
    x, clock, width, ref, rate = _copy()
    assert short.observe(x, 500, width, ref, rate) == "boundary"
    assert short.observe(x, clock, width, clock, rate) == "boundary"
    for kind in ("reverse", "mute", "double"):
        y = x.copy()
        lane = slice(clock-3000, clock+3000)
        if kind == "reverse":
            y[lane] = y[lane][::-1]
        elif kind == "mute":
            y[lane] = 0.
        else:
            y[clock+1000:clock+2000] = x[clock-400:clock+600]
        record = short.observe(y, clock, width, ref, rate)
        assert short.verify(record, width, rate)["status"] not in ("repeated", "partial")
    x[clock] = np.nan
    with pytest.raises(ValueError):
        short.observe(x, clock, width, ref, rate)


def test_report_rechecks_controls_and_signs():
    x, clock, width, ref, rate = _copy()
    record = short.observe(x, clock, width, ref, rate)
    for patch in (lambda d: d.pop(), lambda d: d[0][2][0].pop(),
                  lambda d: d[0][2][1][0].__setitem__(1, float("nan")),
                  lambda d: d[3].__setitem__(1, 0),
                  lambda d: d[2][2][0][0].__setitem__(1, 3.)):
        bad = copy.deepcopy(record)
        patch(bad)
        with pytest.raises(ValueError):
            short.verify(bad, width, rate)
    bad = copy.deepcopy(record)
    bad[1][2] = None
    assert short.verify(bad, width, rate)["status"] == "refused"
    bad = copy.deepcopy(record)
    bad[-1][2] = bad[0][2]
    assert short.verify(bad, width, rate)["failed"] == [["erase_body", 0]]
    bad = copy.deepcopy(record)
    for row in bad[2][2][0]:
        row[0] += 13
    assert short.verify(bad, width, rate)["failed"] == [["spread", 0]]


def test_search_plan_excludes_same_and_neighbouring_slots():
    for _, case, rows in cli._plans():
        for i, _, _, _, refs, _ in rows:
            assert all(2 <= abs((i-1)*4-j) <= 4*case["meter"] for j, _, _ in refs)


def test_repeatable_contacts_are_not_proof_of_percussion():
    data = cli.read_bank()
    report = cli.score(data, detail=True)
    assert report["groups"]["unresolved"] == dict(unconfirmed=31, conflict=1, recurrent_contact=1)
    assert report["groups"]["known"] == dict(unconfirmed=170, recurrent_contact=59,
                                            conflict=37, incomplete=31)
    assert report["controls"] == dict(readings=4927)
    assert report["links"]["repeated"] == 379 and not report["approved"]
    assert report["previous_drums"] == dict(exact=10, within_250us=39, within_3ms=4, different=6)
    cases = {(k, i): (report, refs) for k, i, _, _, report, refs in report["cases"]}
    conflict, _ = cases["orig2B", 10]
    assert conflict["status"] == "conflict" and conflict["bounds"] == [1262, 1314]
    mark, links = cases["orig2B", 12]
    assert mark["bounds"] == [823, 823] and mark["status"] == "recurrent_contact"
    assert [v["reference"] for v in links] == [[46, "rise"]]
    issues = [v for k, i, _, t, v, _ in report["cases"] if k == "orig3A"
              and t is not None and v.get("offset") == -1281]
    assert len(issues) == 5
    data["recordings"][0][2][0][4].pop()
    with pytest.raises(ValueError):
        cli.score(data)
