import json

import numpy as np
import pytest

from superdj.pulse_rises import local_rises, _local_group


def make_sample(rate, meter, offset=0):
    ticks = np.arange(4*meter)*round(rate*.10)+round(rate*.25)
    rng = np.random.default_rng(42)
    x = np.zeros((ticks[-1]+round(rate*.25), 2), dtype=np.float32)
    length = round(rate*.012)
    for t in ticks:
        at = t+offset
        x[at:at+length] = rng.uniform(.1, .5, (length, 2))
    return x, ticks


@pytest.mark.parametrize("rate,meter,offset", [(16000, 3, -1), (44100, 4, 1),
                                                (48000, 3, 13), (96000, 4, 119)])
def test_every_subdivision_and_absolute_origin(rate, meter, offset):
    x, t = make_sample(rate, meter, offset)
    original = x.copy()
    delta = 12971
    out = local_rises(x, t, rate, origin=delta)
    assert np.array_equal(x, original)
    assert out["advisory_only"] and not out["skipped"] and out["examined"] == 4*meter
    assert len(out["cells"]) == len(t)
    for j, row in enumerate(out["cells"]):
        assert row["slot"] == j and row["guide"] == delta+t[j]
        assert row["frame"] == delta+t[j]+offset
        assert row["status"] == "acoustic_rise"
        lo, hi = row["corroborating_frames"]
        assert lo <= row["frame"] <= hi and (hi-lo)*4000 <= rate
        front, = row["fronts"]
        assert front["challenge"]["passed"] and len(front["challenge"]["checks"]) == 14
        assert all(lo <= n <= hi for hit in front["evidence"]
                   for obs in hit["estimates"] for n in obs)
        for q in front["challenge"]["checks"]:
            assert q["passed"]
            if q["mode"] == "move":
                assert q["observed"][0][0] == row["frame"]+q["samples"]
            else:
                assert not q["observed"]
    assert json.loads(json.dumps(out, allow_nan=False)) == out


def test_silence_steady_tone_and_one_sided_percussion():
    x, t = make_sample(16000, 3)
    x[:, 1] = 0
    y = np.sin(np.arange(len(x))*.32)
    # A panned strike is a real acoustic event. Its mid and side
    # are copies, so they cannot certify two independent instruments.
    one = local_rises(x, t, 16000)
    assert len(one["cells"]) == len(t)
    assert all(row["frame"] == int(t[j]) for j, row in enumerate(one["cells"]))
    assert all(hit["view"] == "MS" for c in one["cells"]
               for p in c["fronts"] for hit in p["evidence"])
    for audio in [x*0, np.column_stack([y, y])]:
        assert local_rises(audio, t, 16000)["cells"] == []


def test_two_attacks_and_unchecked_attack_are_not_single_hits():
    x, t = make_sample(16000, 3)
    first = t[0]
    x[first+430:first+620] = x[first:first+190]
    result = local_rises(x, t, 16000)
    first, other = result["cells"][:2]
    assert first["status"] == "competing_rises" and first["frame"] is None
    assert len(first["fronts"]) == 2 and other["frame"] == t[1]
    measured = local_rises(x, t, 16000, challenge=False)["cells"][1]
    assert measured["status"] == "unverified_rise" and measured["frame"] is None
    assert measured["corroborating_frames"] is None


def test_truncated_margin_is_distinct_from_no_sound():
    x, t = make_sample(48000, 4)
    start = t[0]-4000
    out = local_rises(x[start:], t-start, 48000, origin=int(start))
    row = out["cells"][0]
    assert row["slot"] == 0 and row["fronts"][0]["frame"] == t[0]
    assert row["frame"] is None
    assert row["fronts"][0]["challenge"]["status"] == "incomplete_context"
    assert out["cells"][1]["frame"] == t[1]
    start = t[0]-300
    out = local_rises(x[start:], t-start, 48000)
    assert out["skipped"] == [0] and out["examined"] == 15


def test_replacement_at_the_same_phase_is_exposed():
    x, t = make_sample(16000, 3)
    # A repeated attack, copied from the exact position of the donor,
    # cannot survive the negative test unchallenged.
    at, d = int(t[4]), round(80.25*16)
    x[at+d-65:at+d+65] = x[at-65:at+65]
    row = next(q for q in local_rises(x, t, 16000)["cells"] if q["slot"] == 4)
    assert row["frame"] is None
    assert any(q["mode"] == "replace" and not q["passed"]
               for q in row["fronts"][0]["challenge"]["checks"])


def test_no_chaining_across_a_bounded_group():
    z = [dict(bounds=[p, p+1], frame=p) for p in (25, 30, 35, 40)]
    assert [g["bounds"] for g in _local_group(z, 48000)] == [[25, 36], [40, 41]]


def test_inputs_are_validated():
    x, t = make_sample(16000, 4)
    for kw in [dict(origin=True), dict(origin=-1), dict(challenge=1)]:
        with pytest.raises(ValueError):
            local_rises(x, t, 16000, **kw)
    for y, g, rate in [(None, t, 16000), (x, t[:-1], 16000),
                       (x[:, 0], t, 16000), (x, t, 8000), (x*np.nan, t, 16000)]:
        with pytest.raises(ValueError):
            local_rises(y, g, rate)

@pytest.mark.parametrize("rate,meter", [(16000, 3), (44100, 4), (48000, 3), (96000, 4)])
def test_verified_full_clock_in_both_meters(rate, meter):
    x, t = make_sample(rate, meter, -1)
    old = x.copy()
    result = local_rises(x, t, rate, origin=27003, verify=True)
    assert np.array_equal(old, x)
    assert len(result["cells"]) == len(t)
    for row in result["cells"]:
        assert row["frame"] == int(t[row["slot"]])-1+27003
        tests = row["fronts"][0]["challenge"]["checks"]
        assert len(tests) == 34 and all(v["passed"] for v in tests)
        for q in tests:
            if q["mode"] in ("move", "gain", "swap", "invert"):
                frame, lo, hi = q["centred"]
                assert lo <= frame <= hi and frame == row["frame"]+q["samples"]
            else:
                assert not q["observed"] and "centred" not in q
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_new_replacement_intervention_withholds_a_contact():
    x, t = make_sample(16000, 3)
    at, d = int(t[4]), round(240.35*16)
    x[at+d-65:at+d+65] = x[at-65:at+65]
    def target(verify):
        out = local_rises(x, t, 16000, verify=verify)
        return next(v for v in out["cells"] if v["slot"] == 4)
    assert target(False)["frame"] == at
    report = target(True)
    assert report["frame"] is None
    tests = report["fronts"][0]["challenge"]["checks"]
    assert any(q["mode"] == "replace" and not q["passed"] and q["samples"] == d
               for q in tests)


def test_verification_requires_context_and_real_controls():
    x, t = make_sample(16000, 3)
    for kw in [dict(verify=True, challenge=False), dict(verify=1), dict(verify="yes")]:
        with pytest.raises(ValueError):
            local_rises(x, t, 16000, **kw)
    cut = 1000
    before = local_rises(x[cut:], t-cut, 16000, origin=cut)
    after = local_rises(x[cut:], t-cut, 16000, origin=cut, verify=True)
    assert before["cells"][0]["frame"] == t[0]
    assert after["cells"][0]["frame"] is None
    assert after["cells"][0]["fronts"][0]["challenge"]["status"] == "incomplete_context"
    assert after["cells"][1]["frame"] == t[1]


def test_recheck_keeps_clock_and_neighbours():
    x, t = make_sample(16000, 3)
    t[6] -= 96
    before = local_rises(x, t, 16000, verify=True)
    again = local_rises(x, t, 16000, verify=True, examine=[7, 5, 6, 6, np.int32(5)])
    assert again["cells"] == [r for r in before["cells"] if r["slot"] in (5, 6, 7)]
    assert again["examined"] == 3
    assert local_rises(x, t, 16000, examine=[])["examined"] == 0
    for positions in (True, 1, [1.1], [True], [-1], [len(t)]):
        with pytest.raises(ValueError):
            local_rises(x, t, 16000, examine=positions)
