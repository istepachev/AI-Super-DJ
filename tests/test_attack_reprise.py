"""A repeated carrier can be clear while the two bass envelopes differ."""
from copy import deepcopy

import numpy as np
import pytest

from superdj import attack_reprise as engine
from tools import review_phrase_response as audit


def pair(rate, shift=0, both=False):
    rng = np.random.default_rng(5507)
    high = rng.normal(0., .008, (rate//2, 2))
    t = np.arange(rate//5)/rate
    pulse = .38*np.sin(2*np.pi*87.*t)*np.exp(-13.*t)
    a, b = rate, 3*rate
    x = rng.normal(0., .003, (4*rate, 2))
    for k in (a+shift, b):
        x[k-rate//4:k-rate//4+len(high)] += high
    for k in ((a+shift, b) if both else (b,)):
        x[k:k+len(t)] += pulse[:, None]
    return x.astype("float32"), a, b


@pytest.mark.parametrize("rate", [32000, 44100, 48000, 96000])
@pytest.mark.parametrize("shift", [-125, 0, 208])
def test_absolute_time_and_carrier_are_separate(rate, shift):
    x, a, b = pair(rate, shift)
    original = x.copy()
    row = engine.compare(x, a, b, rate)
    result = engine.assess(row, rate)
    assert result["phase"] == "continuous"
    assert result["relative_frames"] == [shift, shift]
    assert result["bass"] == "reference_only"
    assert result["reversal_or_silence"] == 0
    assert result["role_changed"] is result["playback_changed"] is False
    assert result["advisory_only"]
    np.testing.assert_array_equal(x, original)


def test_matching_low_envelope_is_not_a_new_beat():
    x, a, b = pair(48000, both=True)
    evidence = engine.compare(x, a, b, 48000)
    report = engine.assess(evidence, 48000)
    assert report["bass"] == "both_rise"
    assert "frame" not in report and not report["role_changed"]
    blank = engine.assess(engine.compare(x*0., a, b, 48000), 48000)
    assert blank["phase"] == "unconfirmed"
    assert blank["bass"] == "reference_weak"


def test_reversal_and_single_short_impulse_are_vetoes():
    x, a, b = pair(48000)
    row = engine.compare(x, a, b, 48000)
    row["nulls"][0] = deepcopy(row["scans"][0][1])
    assert engine.assess(row, 48000)["phase"] == "false_match"
    row["nulls"][0][-1] = None
    blocked = engine.assess(row, 48000)
    assert blocked["phase"] == "ambiguous_reversal" and blocked["relative_frames"] is None


@pytest.mark.parametrize("change", ["pop", "excess", "shift", "nan", "empty", "controls"])
def test_missing_counterfactuals_do_not_pass(change):
    x, a, b = pair(48000)
    row = engine.compare(x, a, b, 48000)
    if change == "pop":
        row["scans"].pop()
    if change == "excess":
        row["powers"][1].append([-8, -8])
    if change == "shift":
        row["scans"][2][0] += 1
    if change == "nan":
        row["powers"][0][0][0] = float("nan")
    if change == "empty":
        row["nulls"].pop()
    if change == "controls":
        row["scans"][4][1].pop()
    with pytest.raises(ValueError):
        engine.assess(row, 48000)


@pytest.mark.parametrize("meter", [3, 4])
def test_reference_never_changes_position_in_the_bar(meter):
    def row(k):
        return dict(guide=5000+12345*k, votes=5, phase="stable",
                    sounds=[["drums", 155]], gap=False)

    rows = [row(i) for i in range(16*meter)]
    rows[0].update(sounds=[], gap=True)
    items = list(audit.pairs(rows, meter))
    assert items[0] == (1, "unresolved", [4*meter+1, 4, 5155, 5155+4*meter*12345])
    for i, _, ref in items:
        assert ref[0]-i == meter*ref[1] and i != ref[0]
    for i in range(len(rows)):
        if i % meter == 0:
            rows[i]["sounds"] = []
    assert next(audit.pairs(rows, meter))[-1] is None


def test_bad_local_clocks_rejected():
    x, a, b = pair(48000)
    for position in (-1, 31, .5, False, b, b-1000, len(x)-1):
        with pytest.raises(ValueError):
            engine.compare(x, position, b, 48000)
    x[a] = np.nan
    with pytest.raises(ValueError):
        engine.compare(x, a, b, 48000)


def test_all_384_positions_and_every_unknown_are_retained():
    bank = audit.read_bank()
    report = audit.evaluate(bank, detail=True)
    assert sum(v["population"] for v in report["groups"].values()) == 384
    assert report["groups"]["unresolved"] == dict(
        population=33, reference_only=22, unconfirmed=21,
        continuous=10, reference_weak=8, ambiguous=3, after_only=2)
    assert report["groups"]["known"]["reference_only"] == 6
    assert report["groups"]["known"]["ambiguous_reversal"] == 13
    assert not sum(v["false_match"] for v in report["groups"].values())
    earth = [q for q in report["disputed"] if q["key"] == "orig4B"]
    assert len(earth) == 22 and sum(q["bass"] == "reference_only" for q in earth) == 19
    assert all(v["role_changed"] is False for v in earth)
    group = report["cases"]["orig4B"]["detail"][4:20]
    assert [v["bars"] for v in group] == [4]*16
    assert np.median([v["target_db"][1] for v in group]) == pytest.approx(-.0478485)
    assert np.median([v["reference_db"][1] for v in group]) == pytest.approx(13.7643555)
    bank["cases"][-1]["observations"][0][2][0] += 1
    with pytest.raises(ValueError, match="reassigned"):
        audit.evaluate(bank)
