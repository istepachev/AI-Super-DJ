"""Cross-check every recorded request against its independent, pre-edit target."""
from collections import Counter

import pytest

from tools.benchmark_deck_transport import cases, score


def test_all_eligible_groups_on_twenty_decks_keep_their_unchanged_neighbours():
    lanes, trials = cases()
    summary = score(lanes, trials)
    assert not summary["live"] and not summary["cleared"]
    assert summary["counts"] == dict(decks=20, eligible=33, protected=7, unassigned=4,
                                     observed=2046, checked_slots=2060)
    expected = {"baseline": 0, "translation": 6, "native": 29, "combined": 31}
    for key, n in expected.items():
        assert summary["methods"][key] == dict(
            moved=n, exact=1789+n, within_250us=2002+n,
            over_3ms={"baseline": 2, "translation": 0, "native": 0, "combined": 0}[key])
    assert len(trials) == 20
    counts = Counter()
    for trial in trials:
        for key, values in trial["previous_moves"].items():
            counts[key] += len(values)
    assert counts == {"translation": 6, "native": 27, "combined": 29}
    refused = [(t["sequence"], t["side"], p["index"]+1)
               for t in trials for p in t["combined"]["refused"]]
    assert refused == [(28, "b", 110), (43, "b", 4)]
    decisions = {(t["sequence"], t["side"], p["index"]+1): p
                 for t in trials for p in t["combined"]["decisions"]}
    assert len(decisions[55, "b", 114]["witnesses"]) > 4
    assert decisions[60, "b", 20]["wider_join"]
    assert {row["method"] for row in decisions.values()} == {
        "native_stereo", "bright_and_derivatives", "unanimous_stereo"}


@pytest.mark.parametrize("change", ["guard", "deck", "delay", "missing", "extra", "level", "stale"])
def test_changed_guards_and_incomplete_trials_fail_closed(change):
    lanes, trials = cases()
    first = next(t for t in trials if t["combined"]["decisions"])
    if change == "guard":
        first["clock"]["protected"].append(first["requests"][0])
    elif change == "deck":
        first["deck"] = "0"*64
    elif change == "delay":
        first["combined"]["decisions"][0]["shift"] += 1
    elif change == "missing":
        trials.pop()
    elif change == "extra":
        trials.append(first)
    elif change == "level":
        first["combined"]["gain"] = -.101
    else:
        first["combined"]["moved"].clear()
    with pytest.raises(ValueError):
        score(lanes, trials)
