"""Private-audio replay contracts and small generated stereo fixtures."""
from collections import Counter
import json

import numpy as np
import pytest

from superdj.attack_continuity import discontinuity
from superdj.attack_intervals import interval_review
from superdj.attack_rises import _extra_probes, audit_rises, probe_rise
from superdj.pulse_rises import _tests
from superdj.pulse_texture_probes import _trials
from tools import benchmark_landmarks as bench


def test_fixed_denominators_include_old_misses_and_missing_inputs():
    cases = bench.read_cases()
    assert len({c["key"] for c in cases}) == len(cases) == 41
    assert len({c["sha256"] for c in cases}) == 27
    assert Counter(c["meter"] for c in cases) == {3: 11, 4: 30}
    assert all(len(c["pcm"]) == len(c["sha256"]) == 64 for c in cases)
    assert all(set(c) <= {"key", "meter", "pcm", "sha256", "ticks", "texture", "intervals", "rises"}
               for c in cases)
    landmarks = [e for c in cases for q in c.get("texture", {}).values() for e in q["events"]]
    intervals = [e for c in cases for e in c.get("intervals", [])]
    rises = [e for c in cases for e in c.get("rises", [])]
    assert len(landmarks) == 1223 and len(intervals) == 1103 and len(rises) == 1279
    assert sum(row[2] == "alternate" for row in intervals) == 130
    assert len(landmarks)*len(list(bench._texture_probes())) == 24460
    assert len(landmarks)*len(list(_trials(48000))) == 50143
    assert len(intervals)*len(list(bench._interval_probes())) == 28678
    assert len(rises)*(len(_tests(48000, True))+len(list(_extra_probes(48000)))) == 79298
    assert sum(len(row[-1]) for row in landmarks) == 54
    assert sum(len(row[-1]) for row in rises) == 13
    assert {row[0] for c in cases if c["key"] == "orig1A"
            for row in c["rises"] if row[-1]} >= {171, 251}
    with pytest.raises(ValueError, match="unavailable"):
        bench.evaluate(cases, {}, "", None)
    assert not bench.evaluate([], {}, "", None)["passed"]


def test_evaluate_decodes_once_and_preserves_every_failure():
    case = dict(key="a", sha256="file", pcm="samples")
    second = dict(case, key="b")
    calls = []

    def decode(path, sha, pcm, ffmpeg):
        calls.append(str(path))
        return 2

    def trial(x, panel):
        assert x == 2
        ok = int(panel["key"] == "a")
        return bench._result(Counter(passed=ok, trials=2), [] if ok else [[3, "missing"]], 1)

    report = bench.evaluate([case, second], {"file": "local"}, "", trial, decode=decode)
    assert calls == ["local"] and not report["passed"] and report["positions"] == 2
    assert report["failed"] == [["b", 3, "missing"]]
    with pytest.raises(ValueError, match="Incompatible"):
        bench.evaluate([case, dict(second, pcm="other")], {"file": "local"}, "", trial, decode=decode)


@pytest.mark.parametrize("rate", [16000, 44100, 48000, 96000])
def test_bounded_cut_cannot_stand_in_for_a_continuous_recording(rate):
    rng = np.random.default_rng(42)
    at = rate//4
    x = rng.uniform(.04, .18, (2*at, 2)).astype(np.float32)
    assert discontinuity(x, at, rate) is None
    assert discontinuity(x, 0, rate) == "insufficient_margin"
    broken = x.copy()
    broken[at:at+round(.001*rate)] = 0.
    assert discontinuity(broken, at, rate) == "digital_gap"
    # A quiet channel alone is not a two-channel gap.
    x[:, 1] = 0.
    assert discontinuity(x, at, rate) is None
    assert discontinuity(x*0., at, rate) is None


def test_rise_audit_keeps_absolute_origin_and_missing_cells_separate():
    rate = 48000
    ticks = np.arange(16)*4800+24000
    slot = 7
    onset = int(ticks[slot])+13
    x = np.zeros((ticks[-1]+24000, 2), dtype=np.float32)
    x[onset:onset+576] = np.random.default_rng(42).uniform(.1, .5, (576, 2))
    clean = x.copy()
    start = 41231
    row = dict(slot=slot, frame=start+onset, guide=int(ticks[slot])+start,
               corroborating_frames=[start+onset]*2)
    archive = dict(cells=[row, dict(slot=2, frame=None)])
    results = audit_rises(x, ticks, rate, archive, origin=start)
    assert results["advisory_only"] and len(results["cells"]) == 1
    cell, = results["cells"]
    assert cell["slot"] == slot and cell["frame"] == start+onset
    assert len(cell["probes"]) == 62
    for p in cell["probes"]:
        if p["mode"] == "move":
            assert p["passed"] and p["pinned"][0] == start+onset+p["samples"]
    assert np.array_equal(x, clean) and archive["cells"][1]["frame"] is None
    assert json.loads(json.dumps(results, allow_nan=False)) == results
    with pytest.raises(ValueError, match="clock"):
        audit_rises(x, ticks, rate, archive)
    with pytest.raises(ValueError, match="bounds"):
        probe_rise(x, ticks, rate, slot, onset, (onset-13, onset))


def test_unavailable_context_does_not_count_as_rejecting_all_substitutions():
    ticks = np.arange(4)*4800+5
    x = np.zeros((24000, 2), dtype=np.float32)
    proof = probe_rise(x, ticks, 48000, 0, 5, [5, 5])
    assert not proof["passed"]
    assert len(proof["probes"]) == 62
    assert all(not q["passed"] and q["status"] == "incomplete_context" for q in proof["probes"])


@pytest.mark.parametrize("rate,meter,shift", [(16000, 3, -313), (48000, 4, 1211)])
def test_off_centre_repeat_needs_two_reciprocal_crops_not_an_absolute_hit(rate, meter, shift):
    rng = np.random.default_rng(34)
    ticks = np.arange(meter+1)*round(rate*.52)+rate
    x = rng.normal(0., .02, (ticks[-1]+rate, 2)).astype(np.float32)
    # The repeated transient lies outside the short centred view.
    pulse = rng.normal(0., .25, (round(rate*.009), 2))
    # Keep both starts outside the central 70 ms even after displacement.
    # Otherwise one ordering quite correctly succeeds in its primary pass.
    left = -round(rate*.107)-min(0, shift)
    for guide, offset in ((ticks[0], 0), (ticks[-1], shift)):
        begin = guide+offset+left
        assert begin+len(pulse) < guide-round(rate*.070)
        x[begin:begin+len(pulse)] += pulse
    original = x.copy()
    result = interval_review(x, ticks, rate, beats_per_bar=meter)
    assert result["advisory_only"] and result["examined"] == 1
    link, = result["links"]
    assert link["reference"] == "alternate"
    assert len(link["corroboration"]) >= 8 and set(link["corroboration"]) == {shift}
    assert np.array_equal(x, original)
    assert result["summary"]["status"] == "few_bars" and not result["summary"]["review_tempo"]
    x[:ticks[0]+rate//3] = 0.
    assert not interval_review(x, ticks, rate, beats_per_bar=meter)["links"]


def test_no_interval_without_evidence_and_no_spurious_negative_controls():
    ticks = np.arange(9)*24000+24000
    case = {"ticks": np.arange(36)*6000+24000, "intervals": [[1, 5, "earlier", [0]*4]]}
    x = np.zeros((ticks[-1]+24000, 2), dtype=np.float32)
    result = bench.check_intervals(x, case)
    assert not result["passed"] and result["counts"]["missing"] == 22
    assert result["counts"]["passed_trials"] == result["counts"]["negative"] == 4
    with pytest.raises(ValueError, match="meter"):
        interval_review(x, ticks, 48000, beats_per_bar=2)

@pytest.mark.parametrize("local", [True, False])
def test_probe_totals_distinguish_core_only_from_full_intervals(local):
    # Exercise result accounting without a decoder. Probes must never
    # supply target times or transformation names to the detector.
    case = {"ticks": np.arange(36)*6000+24000, "intervals": [[1, 5, "earlier", [0]*4]]}
    x = np.zeros((244000, 2), dtype=np.float32)
    for i in (1, 5):
        x[i*24000+24000+18, 0] = 1.
        x[i*24000+24000+22, 1] = -1.

    def impulses(stereo, pairs, centres, rate, reach):
        for i, j in pairs:
            lags = []
            for slot in (i, j):
                patch = stereo[centres[slot]-2048:centres[slot]+2048]
                pos, neg = patch[:, 0].argmax(), patch[:, 1].argmin()
                if pos+4 == neg:
                    lags.append(int(pos))
            if len(lags) == 2:
                yield dict(first=i, second=j, corroboration=[lags[1]-lags[0]]*4,
                           outer_disagreement=local)

    result = bench.check_intervals(x, case, detector=impulses)
    assert result["passed"] and result["counts"]["passed_trials"] == 26
    assert result["counts"]["local_only" if local else "full_context"] == 1
    assert result["counts"]["identical_sample"] == 1


def test_a_stronger_mirrored_direction_vetoes_a_short_ambiguous_match():
    from superdj.attack_intervals import _directions, _recheck
    rate, reach = 48000, 4560
    a = np.random.default_rng(411).normal(0., .12, (1, 19680, 2))
    b = -a[:, ::-1]
    obs = _directions(a, b, rate, reach, (3360, 5280))
    # Unit test the veto independently of the short-crop candidate search.
    votes = [dict(side=side, samples=width, shift=0, lags=[0, 0],
                  score=.52, margin=.29, z=8.)
             for side in (-1, 1) for width in (960, 1250)]
    assert _recheck(a, b, rate, reach, [d[0] for d in obs], votes) is None


def test_conflicting_short_and_long_support_never_clears_a_tempo_fit():
    from superdj.attack_intervals import _recheck
    rate, reach = 48000, 4560
    a, b = np.random.default_rng(86).normal(0., .12, (2, 1, 19680, 2))
    obs = [np.array([[11, .38, .08, 7, 1]]*4)]*2
    votes = [dict(side=side, samples=width, shift=0, lags=[11, 12],
                  score=.65, margin=.09, z=9.)
             for side in (-1, 1) for width in (2832, 3264, 3600, 4032)]
    votes.append(dict(side=1, samples=2496, shift=0, lags=[-15, -15],
                      score=.82, margin=.21, z=8.))
    record = _recheck(a, b, rate, reach, obs, votes)
    assert record["reference"] == "long_crops" and record["outer_disagreement"]
    assert record["all_crops"] == votes and set(record["corroboration"]) == {11, 12}
    assert _recheck(a, b, rate, reach, obs, votes[1:]) is None
    obs[0][0, 0] = 30
    assert _recheck(a, b, rate, reach, obs, votes) is None
