"""Cross-check shortened fitting against the full, independent local search."""
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import butter

from superdj.attack_samples import _observe, challenges, sample_review
from superdj.pulse_sample_search import _measure
from tools.review_failed_quarters import read_pairs
from tools.review_sample_changes import _event, inspect_window, summarize, _pcm_digest


def test_all_33_original_questions_are_bound_to_actual_sample_times():
    src = Path(__file__).parents[1]/"tools"/"sample-events-v1.json.gz"
    raw = gzip.decompress(src.read_bytes())
    assert sha256(raw).hexdigest() == "8cd4c1dc475e97f7d07b902815dbdce3b09a6933494f1c7cb7ec340cfd6e7264"
    report = json.loads(raw)
    tests = challenges(report["rate"])
    assert report["tests"] == len(tests) == 70
    bank = read_pairs()
    total = stable = contacts = kept = 0
    for key, entries in report["data"].items():
        for slot, guide, events in entries:
            total += 1
            previous = bank[key][slot]
            assert slot % 4 == 0 and previous["guide"] == guide
            assert not previous["sounds"]
            contacts += len(events)
            count = 0
            for event in events:
                review = dict(complete=True, passed=event["passed"], checks=event["checks"],
                              bounds=[guide+t for t in event["bounds"]])
                summary = _event(dict(frame=guide+event["offset"], assigned=event["assigned"],
                                      kind=event["kind"], audit=review), guide, tests)
                count += int(summary[4] and summary[5])
            kept += count
            stable += bool(count)
    assert (total, contacts, kept, stable) == (33, 36, 26, 13)


def pair():
    rate = 16000
    at = rate
    audio = np.zeros((2*rate, 2), dtype="f4")
    # Two distinct onsets within a quarter, neither on the nominal beat.
    hits = [{"frame": at-313}, {"frame": at+527}]
    for item in hits:
        i = item["frame"]
        audio[i] = [.4, .55]
        audio[i+1] = [-.21, .03]
    return audio, rate, at, hits


@pytest.mark.parametrize("op,n", [
    ("move", -577), ("move", 577), ("move", 0), ("gain", 0), ("swap", 0),
    ("invert", 0), ("silent", 0), ("mute", 48), ("reverse", 96),
    ("core", -30), ("other", 5419),
])
def test_full_aperture_pruning_does_not_change_competing_peaks(op, n):
    audio, rate, at, hits = pair()
    width = round(.065*rate)
    filt = butter(3, 570., fs=rate, output="sos")
    snapshot = audio.copy()
    outcome = list(_observe(audio, at, width, rate, filt, op, n, hits))
    for hit, found in zip(hits, outcome, strict=True):
        expected = hit["frame"] + (n if op == "move" else 0)
        baseline = _measure(audio, at, width, rate, filt, op, n, hit["frame"])
        assert [(y-expected, k) for y, k in baseline if abs(y-expected)*4000 <= rate] == found
    assert np.array_equal(audio, snapshot)


def test_limited_context_missing_controls_and_full_signed_spread():
    audio, rate, _, hits = pair()
    filt = butter(3, 570., fs=rate, output="sos")
    assert list(_observe(audio, 4800, 1000, rate, filt, "move", 1, hits)) == [None, None]
    tests = (("move", 1), ("move", -1))
    row = dict(frame=90, assigned=True, kind="step",
               audit=dict(complete=True, passed=False, bounds=[83, 97], checks=[
                   ["move", 1, [[7, "step"]], True], ["move", -1, [[-7, "step"]], True]]))
    assert _event(row, 90, tests)[5] is False
    corrupt = deepcopy(row)
    corrupt["audit"]["passed"] = True
    with pytest.raises(ValueError, match="acceptance"):
        _event(corrupt, 90, tests)


def test_crop_preserves_absolute_sample_clock_and_boundaries():
    src = np.zeros((105600, 2), dtype="f4")
    g = [500, 5300, 10100, 14900, 19700, 24500, 29300, 34100]
    info = dict(window="w", source_pcm=_pcm_digest(src), guides=[t+173 for t in g], lo=173)
    checked = inspect_window(info, [0, 4], src)
    outside, quiet = checked["observations"]
    assert outside["skipped"] and outside["guide"] == 673
    assert quiet["verified"] == 0 and quiet["guide"] == 19873
    result = summarize([[159, "w", 0], [161, "w", 4]], {("w", i["slot"]): i for i in [outside, quiet]})
    assert result["counts"][159]["boundary"] == result["counts"][161]["none"] == 1
    with pytest.raises(ValueError, match="samples"):
        inspect_window(dict(info, source_pcm="changed"), [0], src)
    with pytest.raises(ValueError):
        sample_review(src, g, 48000, origin=-5, examine=[0])
