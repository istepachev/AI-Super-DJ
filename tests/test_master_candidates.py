"""Audit actual original and candidate renders, including failed readings."""
from copy import deepcopy

import pytest

from tools import benchmark_master_candidates as replay


@pytest.fixture(scope="module")
def bank():
    return replay.read_bank(), *replay.cases(), replay.read_candidates()


def test_post_limiter_stability_and_every_unresolved_record(bank):
    result = replay.review(*bank, details=True)
    assert result["cleared"] is False
    assert result["rendered_pairs"] == 16 and result["worst_level_db"] < .015
    assert result["edits"] == dict(combined=31, margin=1, components=2,
                                   observed_exact=31, observed_within=34)
    assert result["changes"] == {"within->within": 1962, "late_or_early->within": 29,
                                 "unresolved->within": 2, "late_or_early->late_or_early": 9,
                                 "unresolved->unresolved": 44}
    assert len(result["outside"]) == 53
    for name in ("before", "after"):
        side = result[name]
        assert side["checks"] == 2046 and side["nulls"] == 4092
        assert side["alarms"] == side.get("different_from_deck", 0) == 0
    assert result["before"]["over_3ms"] == 2 and result["after"]["over_3ms"] == 0
    assert result["after"]["within_250us"] == 1993
    assert result["after"]["exact"] == 1837
    assert result["after"]["stable"] == 2002


@pytest.mark.parametrize("case", ["missing", "extra", "level", "gate", "history",
                                  "clock", "unmarked", "omission", "shift", "restored",
                                  "substitution", "negative", "source", "ordinal"])
def test_do_not_silently_drop_or_relabel_failed_probes(bank, case):
    baseline, lanes, trials, candidates = bank
    copy = list(candidates)
    i = next(i for i, t in enumerate(copy) if t["sequence"] == 28)
    p = copy[i] = deepcopy(copy[i])
    b = p["revisions"]["b"]
    aperture = b["expanded"]["110"]
    if case == "missing":
        copy.pop(i)
    elif case == "extra":
        copy.append(p)
    elif case == "level":
        p["candidate"]["norm"] *= 1.1
    elif case == "gate":
        p["candidate"]["voice_audit"]["passed"] = False
    elif case == "history":
        p["original"]["pcm"]["pcm"] = p["candidate"]["pcm"]["pcm"]
    elif case == "clock":
        p["readback"]["a"][0]["target"] += 1
    elif case == "unmarked":
        aperture["ordinary_observation"] = True
    elif case == "omission":
        aperture["after"].pop()
    elif case == "shift":
        aperture["after"][1]["observed"] += 1
    elif case == "restored":
        aperture["standard_after"]["offset"] = 460
    elif case == "substitution":
        b["moved"][0][-1] += 1
    elif case == "negative":
        p["readback"]["a"][0]["study"]["negatives"].pop()
    elif case == "source":
        b["source"] = b["after"]
    else:
        p["sequence"] = 9999
    with pytest.raises(ValueError):
        replay.review(baseline, lanes, trials, copy)
