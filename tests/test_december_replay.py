"""Recover the exact December replay, including every negative result."""
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import pytest

from superdj.attack_samples import challenges
from tools.compare_pulse_windows import RATE, read_bank
from tools.pulse_replay_report import restore
from tools.review_overlapping_guides import compare
from tools.review_unresolved_quarters import CATALOGUE, read_disputes


def _load(name, digest):
    data = (Path(__file__).parents[1]/"tools"/name).read_bytes().replace(b"\r\n", b"\n")
    assert sha256(data).hexdigest() == digest
    return json.loads(data)


def delta():
    return _load("pulse-replay-v2.json",
                 "46d97a5bdc63d9712ac9596b0dbf34bb9a24352908a6ce0792212237501db895")


def test_native_replay_including_every_changed_time_and_control():
    report = delta()
    assert report["pipeline"] == "f21a2302aa2cac4a70f15e186197658fefba80edd6e7c547aa2f0618ad498a60"
    actual = restore(read_bank(), report)
    assert len(actual) == 1705
    assert sum(len(row["offsets"]) for row in actual) == 239284
    assert report["summary"]["total"] == {
        "empty": 84939, "exact": 152551, "lost": 16, "moved": 897, "near": 881,
        "new": 154329, "old": 154345, "over_3ms": 3, "positions": 239284}
    shifts = report["controls"]
    assert shifts["shifts"] == 116792 == sum(shifts["scored"].values())*4
    assert not shifts["alarms"] and len(shifts["unscored"]) == 302
    assert Counter(row[1] % 4 for row in report["changes"] if row[3] is None) == {1: 11, 2: 4, 3: 1}
    assert [row[:4] for row in report["changes"] if row[3] is not None
            and abs(row[3]-row[2])*1000 > 3*RATE] == [
                ["w0019", 104, -98, 72], ["w0024", 16, -89, 66], ["w0024", 120, -95, 72]]
    assert report["unique"]["lost_from_all_windows"] == 11
    changed = deepcopy(report)
    changed["changes"][0][3] += 1
    with pytest.raises(ValueError):
        restore(read_bank(), changed)


def test_duplicate_guides_are_not_independent_and_conflicts_do_not_disappear():
    changes = delta()
    extra = _load("pulse-overlap-replay-v1.json",
                  "2cca9e1dd6c278d400d69570c0133cdbc004caf08005fbdc2f5e3c2fb855e504")
    assert extra["replay"] == changes["offsets_sha256"]
    data = compare(changes, extra=extra["additional"])
    assert data["measurements_sha256"] == extra["measurements_sha256"]
    assert data["advisory_only"]
    assert data["totals"] == dict(overlapping=31407, before=1461, after=1496,
                                  partial_before=333, partial_after=333,
                                  introduced=55, lost_observations=0)
    assert data["current"]["above_3ms"] == 292
    assert data["status"] == dict(disagreement=1301, incomplete=68, now_consistent=20, unique=127)


def test_all_5028_missing_quarters_keep_absent_and_competing_sample_trials():
    proof = _load("pulse-sample-quarters-v1.json",
                  "05fe16a5c49d4ee83f4cad3a48783f7a15998a9a21efb4ec2ec16b33fbf0234b")
    assert proof["advisory_only"] and proof["catalogue"] == CATALOGUE
    trials = proof["trials"]
    assert list(map(tuple, trials)) == list(challenges(RATE))
    assert len(trials) == 70
    assert proof["pipeline"] == "59880c459e67be7181b55a036d862345fabf889a5eada8ba87889f1da502777b"
    counts = defaultdict(Counter)
    verdicts = Counter()
    seen = set()
    for question, entry in zip(read_disputes(), proof["data"], strict=True):
        group, w, slot = question[:3]
        assert entry[:2] == [w, slot] and (w, slot) not in seen
        seen.add((w, slot))
        _, _, state, events = entry
        good = 0
        for offset, method, lo, hi, assigned, stable, failed, absent in events:
            assert method and lo <= offset <= hi and hi-lo >= 0
            assert type(assigned) is type(stable) is bool
            assert len(set(failed+absent)) == len(failed)+len(absent)
            assert all(0 <= i < len(trials) for i in failed+absent)
            assert stable == (not failed and not absent and (hi-lo)*4000 <= RATE)
            verdicts[assigned, stable] += 1
            good += int(assigned and stable)
        if state == "boundary":
            assert not events
        else:
            assert state == ("none" if not good else "one" if good == 1 else "multiple")
        counts[str(group)].update({"positions": 1, state: 1, "kept": good,
                                   "candidates": len(events), "trials": len(trials)*len(events),
                                   "out_of_bounds": sum(len(e[7]) for e in events)})
    assert len(seen) == 5028
    assert verdicts == {(True, True): 4978, (True, False): 1458,
                        (False, True): 43, (False, False): 19}
    assert dict(counts) == proof["counts"]
    assert sum(v["trials"] for v in counts.values()) == 454860
