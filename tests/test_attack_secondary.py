"""An instrument focus cannot change a lock or the preferred listening time."""
from copy import deepcopy
import json

import numpy as np
import pytest

from superdj.attack_refinement import audition
from superdj.attack_secondary import _consensus, _noise_view, _ringing_noise, secondary_review
from tools.benchmark_separated_onsets import summarize


def cell(guide, rate, sign=1):
    raw = guide-round(.009*rate)
    prior = guide+sign*round(.005*rate)
    p = dict(action="additional", source_method="spectrum", drum_method="waveform",
             slot=1, prior_frame=raw, frame=prior, validation={"verified": True},
             trials=[prior, prior+1, prior])
    return dict(slot=1, guide=guide, frame=raw, reason="multiband", secondary_onsets=[p]), prior


def falling_bass(rate, shift):
    guide = round(.15*rate)
    x = np.random.default_rng(59).normal(0., .000003, (2*guide, 2))
    t = guide+round(shift*rate)
    s = np.arange(len(x)-t)/rate
    phase = 57*s+1.45*(1.-np.exp(-s/.010))
    wave = .2*np.sin(2*np.pi*phase+.69)*np.exp(-51*s)
    wave *= np.minimum(1., (np.arange(len(wave))+1)/round(.0009*rate))
    x[t:] += wave[:, None]*[1., -.74]
    return x.astype("float32"), guide, t


@pytest.mark.parametrize("rate", [32000, 44100, 48000, 96000])
@pytest.mark.parametrize("shift", [-.016, .018])
def test_separate_locator_keeps_both_real_markers(rate, shift):
    x, guide, stamp = falling_bass(rate, shift)
    db, prior = cell(guide, rate)
    guides = guide+np.arange(-1, 3)*round(.071*rate)
    rows = [dict(slot=i, locked=True) if i != 1 else db for i in range(4)]
    initial, original = x.copy(), deepcopy(rows)
    report = audition(x, guides, rows, rate)
    assert rows == original and np.array_equal(x, initial)
    assert report[1]["status"] == "protected"
    assert report[1]["original"] == report[1]["first"] == prior
    assert "proposal" not in report[1]
    result = report[1]["secondary_review"]
    assert result["frame"] == stamp and result["advisory_only"] is True
    assert "bass_sweep" in result["methods"]
    assert len(result["views"]) == 3
    assert max(result["trials"])-min(result["trials"]) <= rate/4000
    assert json.loads(json.dumps(report, allow_nan=False)) == report


@pytest.mark.parametrize("reason", ["manual", "locked", "close_pair", "clipped", "chirp_fit",
                                    "bass_body"])
@pytest.mark.parametrize("where", ["row", "event", "companion"])
def test_no_override_of_any_edited_or_protected_measurement(reason, where):
    x, guide, t = falling_bass(48000, .017)
    row, prior = cell(guide, 48000)
    target = dict(row=row, event=row.setdefault("event", {}),
                  companion=row["secondary_onsets"][0])[where]
    target[reason] = True
    assert secondary_review(x, guide, 4800, row, prior, 48000) is None


@pytest.mark.parametrize("change", ["wrong_slot", "outside", "no_drums", "two", "conflict",
                                    "no_proof", "drums_only", "unrelated", "guidance"])
def test_do_not_suggest_extra_instruments_from_unverified_evidence(change):
    x, guide, _ = falling_bass(48000, .018)
    row, prior = cell(guide, 48000)
    p = row["secondary_onsets"][0]
    if change == "outside":
        prior = p["frame"] = guide+2400
        p["trials"] = [prior, prior]
    elif change == "wrong_slot":
        p["slot"] = 0
    elif change == "no_drums":
        p["drum_method"] = "difference"
    elif change == "two":
        row["secondary_onsets"].append(dict(p))
    elif change == "conflict":
        p["trials"][1] = prior-13
    elif change == "no_proof":
        p["validation"] = None
    elif change == "drums_only":
        del p["source_method"]
    elif change == "unrelated":
        p["prior_frame"] -= 1
    elif change == "guidance":
        row["reason"] = "original_stereo"
    assert secondary_review(x, guide, 4800, row, prior, 48000) is None


def test_a_single_competing_time_can_veto_the_whole_search():
    def run(t):
        return dict(frame=t, trials=[t, t])
    checks = [{"a": run(139)}, {"a": run(139)}, {"a": run(139), "b": run(151)}]

    def admit():
        return _consensus(checks, 48000, 90, lambda v: v < 200)

    assert admit()["frame"] == 139
    checks[2]["b"]["trials"][1] += 1
    assert admit() is None
    checks[2]["b"] = run(139)
    del checks[2]["a"]
    assert admit() is None


def test_silence_sustained_notes_and_unrelated_bursts():
    rate = 48000
    t = 5000
    s = np.arange(2*t)/rate
    pure = np.sin(s*600*np.pi)[:, None]*[.28, .39]
    for x in [np.zeros((2*t, 2)), pure]:
        assert _ringing_noise(x, t, rate, t-1300) is None
        assert all(_noise_view(x, t, rate, lag) is None for lag in (0, 2, 3))
    rng = np.random.default_rng(10)
    x = rng.standard_normal((2*t, 2))*.0004
    x[t:] += rng.standard_normal((t, 1))*[.03, .04]
    assert _ringing_noise(x, t, rate, t-1300) is None


def test_report_cannot_select_the_better_answer_after_seeing_the_label():
    row = dict(first=117, original=117, previous=117, quick=117, raw_primary=117,
               instrument=168, expected=117, slot=1, evidence="protected")
    s = summarize([dict(tones=True, rows=[row])])
    assert s["methods"]["first"]["same_sample"] == 1
    assert s["methods"]["instrument"]["within_250us"] == 0
    assert s["first_to_focus"]["lost"] == 1 and not s["first_to_focus"]["preserved"]
    assert s["source_review"]["preserved"]
