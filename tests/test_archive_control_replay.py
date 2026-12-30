"""Cross-check every archived omission against its actual crop and measured trials."""
from collections import Counter
import hashlib
from itertools import accumulate
import json
from pathlib import Path

import pytest

from tools.review_archive_controls import _check_trials


ROOT = Path(__file__).resolve().parents[1]/"tools"


@pytest.fixture(scope="module")
def bank():
    def read(name):
        return json.loads((ROOT/name).read_bytes())
    raw = (ROOT/"pulse-specialist-v1.json").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(raw).hexdigest() == (
        "21bbb023f0df14eec75c2f89c00ddaa8d6e2fc302302318203cc8eafbcf1a71f")
    trial = json.loads(raw)
    delta = read("pulse-replay-v2.json")
    assert trial["pipeline"] == delta["pipeline"] and trial["advisory_only"] is True
    clocks = {a["window"]: [t-a["lo"] for t in accumulate(a["clock"])]
              for a in read("pulse-replay-clocks-v1.json")}
    assert len(clocks) == 1705
    return trial, delta, clocks


def test_all_generic_omissions_have_authentic_shift_controls(bank):
    trial, delta, clocks = bank
    excluded, previously_scored, seen = Counter(), Counter(), set()
    for window, why, row in trial["trials"]:
        _check_trials(row)
        assert row["passed"] is True
        i = row["slot"]
        key = window, i, row["frame"]-clocks[window][i], row["kind"], row["action"]
        assert key not in seen
        seen.add(key)
        if why == "tested":
            previously_scored[row["kind"]] += 1
        else:
            excluded[(*key, why)] += 1
        assert all(moved is None for _, moved in row["trials"][1:])
    controls = delta["controls"]
    assert excluded == Counter(map(tuple, controls["unscored"]))
    assert previously_scored == {k: controls["scored"][k] for k in trial["instruments"]}
    assert (len(seen), sum(excluded.values()), sum(previously_scored.values())) == (407, 302, 105)
    assert sum(len(row["trials"])-1 for _, _, row in trial["trials"]) == 1628
    assert trial["counts"]["displaced_matches"] == 0
    assert controls["shifts"] == 116792 and not controls["alarms"]


def test_prior_losses_and_large_moves_remain_visible(bank):
    trial, delta, clocks = bank
    required = Counter((w, i, old, new) for w, i, old, new, *_ in delta["changes"]
                       if old is not None and (new is None or abs(new-old) > 144))
    got, status = Counter(), Counter()
    for window, old, new, review in trial["prior_changes"]:
        i = review["slot"]
        got[window, i, old, new] += 1
        status[review["status"]] += 1
        t = clocks[window][i]
        assert review["current"] == (None if new is None else t+new)
        assert review["frame"] == t+(old if new is None else new)
        assert review["accepted_for_review"] is False
    assert got == required
    assert status == trial["reasons"] == dict(displaced_rise=15, no_waveform_confirmation=1,
                                              source_agrees=3)


def test_displaced_proof_cannot_be_reported_as_verified(bank):
    _, _, row = bank[0]["trials"][0]
    trials = list(row["trials"])
    trials[-1] = [24, row["trials"][0][1]]
    with pytest.raises(ValueError, match="Inconsistent"):
        _check_trials(dict(row, trials=trials))
    with pytest.raises(ValueError, match="Missing"):
        _check_trials(dict(row, trials=trials[:-1]))
