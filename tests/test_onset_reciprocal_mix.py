"""A return to the same dry instant cannot grant the rendered mix a pass."""
from copy import deepcopy

import numpy as np
import pytest

from superdj import onset_reciprocal_mix as checks
from tools import benchmark_reciprocal_mix as review


def test_all_eligible_dry_positions_get_a_master_or_an_explicit_refusal():
    report = review.evaluate(review.read_bank())
    assert report["counts"] == {"search_boundary": 2, "opponent_response": 1, "additional": 2,
                                "unconfirmed": 2, "previous_objection": 1}
    cases = {(row["sequence"], row["side"], row["slot"]): row["result"]
             for row in report["cases"]}
    assert len(cases) == 8
    for key, span in [((42, "b", 86), [-10, 0]), ((59, "a", 44), [4, 8])]:
        assert cases[key]["signed"] == {"isolated": span, "master": span, "transfer": [0, 0]}
        assert cases[key]["relative_to_plan"] == "within_250us"
    assert cases[29, "a", 80]["status"] == "opponent_response"
    assert cases[43, "b", 30]["direct"] is False
    assert cases[43, "b", 30]["fitted"] == [True, True]
    assert cases[58, "a", 58]["status"] == "previous_objection"
    assert report["advisory_only"] and not report["cleared"] and not report["playback_changed"]


@pytest.fixture(scope="module")
def observed():
    proof = next(row[-1] for row in review.read_bank()["cases"] if row[:3] == [42, "b", 86])
    old = next(row[-1] for row in review.dry.read_bank()["receipts"] if row[:3] == [42, "b", 86])
    for n, paths, ledgers in review.clean.baseline.plans(review.clean.baseline.read_bank()):
        if n == 42:
            rows = review.clock.unpack(review.clean.before(paths))
            return rows["b"][86], ledgers["b"][86], dict(proof, dry=old)


def test_one_missing_absence_check_vetoes_a_positive(observed):
    row, prior, trial = deepcopy(observed)
    trial["absent"][2][1].append(0)
    assert checks.assess(row, prior, trial, 44100)["status"] == "opponent_response"
    trial["absent"].pop()
    with pytest.raises(ValueError, match="opponent"):
        checks.assess(row, prior, trial, 44100)


def test_even_one_spectral_rival_in_an_incomplete_view_vetoes_a_positive(observed):
    row, prior, trial = deepcopy(observed)
    trial["fitted"][0][1]["spectral"].append(2)
    assert checks.assess(row, prior, trial, 44100)["status"] == "competing"
    trial["direct"]["observed"]["rate"] = 48000
    with pytest.raises(ValueError, match="clock"):
        checks.assess(row, prior, trial, 44100)


def test_no_pad_at_the_master_boundary():
    x = np.zeros((20000, 2), dtype="f")
    with pytest.raises(ValueError, match="lengths"):
        checks.examine(x, x, x[:-1], x, 5000, 5000, 44100)
    with pytest.raises(ValueError, match="Incomplete"):
        checks.examine(x, x, x, x, 5000, 500, 44100)
