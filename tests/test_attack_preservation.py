"""Sample identity, guards, conflicts, and level checks for both channels."""
import json

import numpy as np
import pytest

from superdj.attack_preservation import _identity, _patch, review_native


def material(rate, meter, *, noise=0.):
    rng = np.random.default_rng(9703)
    time = np.arange(4*meter)
    src = np.rint(rate*(.14+time*.123)).astype(int)
    dst = np.rint(rate*(.11+time*.137)).astype(int)
    a, b = [rng.normal(scale=noise, size=(int(grid[-1]+.17*rate), 2)).astype("f")
            for grid in (src, dst)]
    shifts = np.rint(rate*np.array([.003, -.004, .0005, -.002]*meter)).astype(int)
    groups = {}
    for i, d in enumerate(shifts):
        m = round(rate*(.002 if i % 2 else -.0035))
        groups[i] = [m]
        duration = round(.013*rate)
        wave = rng.choice([-.115, .115], size=duration)
        stereo = np.column_stack((wave, wave*(-1. if i % 2 else .65)))
        for arr, pos in ((a, src[i]+m), (b, dst[i]+m+d)):
            arr[pos:pos+len(stereo)] += stereo
    return a, b, src, dst, groups, shifts


@pytest.mark.parametrize("rate", [32000, 44100, 48000, 96000])
@pytest.mark.parametrize("meter", [3, 4])
def test_native_stereo_preserves_subdivisions_and_a_protected_neighbour(rate, meter):
    a, b, src, dst, groups, _ = material(rate, meter, noise=1.e-6)
    old = a.copy(), b.copy()
    result, report = review_native(a, b, src, dst, rate, groups, protected=[4])
    assert np.array_equal(a, old[0]) and np.array_equal(b, old[1])
    assert report["candidate_only"] and not report["cleared"]
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["refused"] == [dict(index=4, reason="protected")]
    assert len(report["transferred"]) == 4*meter-1
    assert len(report["joins"]) == 2*(4*meter-1)
    assert all(f["quality"]["passed"] for f in report["joins"])
    radius = round(rate*.033)
    assert np.array_equal(b[dst[4]-radius:dst[4]+radius],
                          result[dst[4]-radius:dst[4]+radius])
    assert np.array_equal(b[:radius], result[:radius])
    assert np.array_equal(b[-radius:], result[-radius:])
    for entry in report["transferred"]:
        i = entry["index"]
        k, t, size = entry["source_start"], entry["deck_start"], entry["frames"]
        assert size >= round(.030*rate)
        assert np.array_equal(a[k:k+size], result[t:t+size])
        assert k-src[i] == t-dst[i]
        assert report["verified"][i]["offset"] == entry["phase"] != 0
        assert all(abs(entry["phase"]-v) <= 1 for v in groups[i])


def test_identity_rejects_strong_second_channel_on_a_different_clock():
    rate = 48000
    a, b, x, y, groups, shifts = material(rate, 4)
    i = 3
    phase, delta = groups[i][0], shifts[i]
    reference = dict(method="bright", correlation=.9, offset=phase+delta,
                     matched_offset=phase+delta)
    assert _identity(a, b, x[i], y[i], phase, reference, rate)
    b[:, 1] = np.roll(b[:, 1], 17)
    assert _identity(a, b, x[i], y[i], phase, reference, rate) is None
    output, report = review_native(a, b, x, y, rate, {i: groups[i]})
    assert output is b and not report["transferred"]


@pytest.mark.parametrize("variant", ["reverse", "silent", "substitute", "early", "halo", "level"])
def test_failed_group_leaves_no_partial_audio(variant):
    rate = 44100
    a, b, x, y, groups, _ = material(rate, 3)
    i = 2
    if variant == "reverse":
        a = a[::-1]
    if variant == "silent":
        a *= 0.
    if variant == "substitute":
        a = np.random.default_rng(44).normal(size=a.shape).astype("f")*.02
    if variant == "early":
        x[0] = 4
        i = 0
    if variant == "halo":
        groups[i].append(round(-.035*rate))
    if variant == "level":
        b *= .22
    before = b.copy()
    out, info = review_native(a, b, x, y, rate, {i: groups[i]})
    assert np.array_equal(before, b) and out is b
    assert len(info["refused"]) == 1 and not info["joins"] and not info["transferred"]


def test_native_patch_cannot_join_opposite_polarity_on_a_loud_sustain():
    rate = 48000
    a = np.full((2*round(rate*.055), 2), .21, dtype="f")
    trial, why = _patch(a, -a, len(a)//2, [0], rate)
    assert not trial and why == "coherence"


def test_repetition_requires_multiple_contexts_and_unanimous_timing():
    rate = 48000
    a, b, x, y, groups, shifts = material(rate, 4)
    phase, d = groups[0][0], shifts[0]
    row = dict(method="recurring", correlation=.98, offset=phase+d, matched_offset=phase+d)
    assert _identity(a, b, x[0], y[0], phase, dict(row, support=3), rate)
    for extra in (dict(support=2), dict(support=5, matched_offset=phase+d+13),
                  dict(support=5, competing_offset=0), dict(support=3, correlation=.64)):
        assert _identity(a, b, x[0], y[0], phase, dict(row, **extra), rate) is None


def test_combined_preserves_the_translation_and_all_refusals(monkeypatch):
    from superdj import attack_transport as move
    from superdj.attack_preservation import review_combined
    rate = 48000
    a, b, x, y, groups, _ = material(rate, 4)
    native = 2
    # Hold a single position out of the translation trial. Native matching
    # and both complete PCM readbacks still have to succeed independently.
    original = move._evidence

    def restrict(source, deck, src, dst, *args, **kwargs):
        if src != x[native]:
            return original(source, deck, src, dst, *args, **kwargs)

    monkeypatch.setattr(move, "_evidence", restrict)
    chosen = {i: groups[i] for i in (0, native, 4)}
    first, first_proof = move.review_transport(a, b, x, y, rate, chosen, protected=[4])
    mixed, proof = review_combined(a, b, x, y, rate, chosen, protected=[4])
    assert [z["index"] for z in first_proof["transferred"]] == [0]
    assert [z["index"] for z in proof["transferred"]] == [0, native]
    assert proof["translation_refusals"] == first_proof["refused"]
    assert proof["refused"] == [dict(index=4, reason="protected")]
    assert proof["transferred"][-1]["method"] == "native_stereo"
    assert np.array_equal(mixed[:y[1]], first[:y[1]])
    assert np.array_equal(mixed[y[3]:], b[y[3]:])
    assert proof["verified"][native]["offset"] == proof["transferred"][-1]["phase"]
    assert proof["candidate_only"] and not proof["cleared"]


def test_rejected_native_change_cannot_damage_a_prior_verified_group(monkeypatch):
    from superdj import attack_preservation as ap
    from superdj import attack_transport as move
    a, b, x, y, groups, _ = material(48000, 4)
    original = move._evidence

    def restrict(source, deck, src, dst, *args, **kwargs):
        if src != x[2]:
            return original(source, deck, src, dst, *args, **kwargs)

    honest = ap.review_native

    def corrupted(*args, **kwargs):
        candidate, report = honest(*args, **kwargs)
        assert report["transferred"]
        candidate[y[0], 1] += .001
        return candidate, report

    monkeypatch.setattr(move, "_evidence", restrict)
    monkeypatch.setattr(ap, "review_native", corrupted)
    groups = {i: groups[i] for i in (0, 2)}
    first, _ = move.review_transport(a, b, x, y, 48000, groups)
    after, proof = ap.review_combined(a, b, x, y, 48000, groups)
    assert proof["native_rollback"] == "guard"
    assert np.array_equal(after, first)
    assert [o["index"] for o in proof["transferred"]] == [0]


def test_clock_binds_the_requested_native_preview_to_both_pcm_inputs():
    from tools.review_deck_transport import pcm_id, verify
    a, b, x, y, groups, _ = material(48000, 3)
    plan = dict(schema="interior-clock-v1", rate=48000, source_pcm=pcm_id(a),
                deck_pcm=pcm_id(b), source_frames=x.tolist(), deck_frames=y.tolist(),
                groups=[dict(index=i, marks=m) for i, m in groups.items()], protected=[])
    for method in ("native", "combined"):
        out, receipt = verify(a, b, 48000, plan, method=method)
        assert receipt["method"] == method
        assert receipt["candidate_pcm"] == pcm_id(out) != plan["deck_pcm"]
        assert not receipt["refused"]
    with pytest.raises(ValueError, match="Unsupported"):
        verify(a, b, 48000, plan, method="unknown")


def short_front(rate, duration=.0034, level=.095):
    rng = np.random.default_rng(600135)
    grid = round(.1*rate)
    a, b = [np.zeros((2*grid, 2), dtype="f") for _ in range(2)]
    shift = round(.001*rate)
    n = round(duration*rate)
    size = round(.016*rate)
    common = rng.choice([-.115, .115], size=(n, 2))
    tail = rng.normal(0., level, size=(size-n, 2))
    # A simultaneous source changes in only one channel after the attack.
    for arr, pos in ((a, grid), (b, grid+shift)):
        arr[pos:pos+n] = common
        arr[pos+n:pos+size, 0] = tail[:, 0]
        arr[pos+n:pos+size, 1] = rng.normal(0., level, size=size-n)
    return a, b, grid, shift



def test_short_attacks_need_the_same_delay_in_both_channels_and_both_differences():
    from superdj import attack_preservation as ap
    rate = 48000
    a, b, k, shift = short_front(rate, .0029, .1)
    row = ap.measure_deck_fronts(a, b, [k], [k], rate)[0]
    assert row["offset"] == row["matched_offset"] == shift
    assert _identity(a, b, k, k, 0, row, rate) is None
    marks = [0, -18]
    entries = _identity(a, b, k, k, 0, row, rate, marks)
    assert len(entries) == 4+2*len(marks)*2
    for v in entries[4:]:
        assert v["order"] in (1, 2) and v["mark"] in marks
        assert len(v["views"]) == 3
        assert all(w[0] == shift and w[3] for w in v["views"])
    fixed, report = review_native(a, b, [k], [k], rate, {0: marks})
    assert report["transferred"] and not report["refused"]
    assert np.array_equal(fixed[k-300:k+300], a[k-300:k+300])
    assert _identity(a, b, k, k, 0, row, rate, [0, 49]) is None
    for d in (-816, -24, 24, 816):
        for lane in (slice(None), slice(1), slice(1, 2)):
            other = b.copy()
            other[:, lane] = np.roll(other[:, lane], d, axis=0)
            assert _identity(a, other, k, k, 0, row, rate, marks) is None


def test_a_phase_beyond_the_deck_readback_is_not_clipped_to_the_edge():
    from superdj import attack_preservation as ap
    a, b, x, y, groups, _ = material(48000, 4)
    false_front = dict(offset=384, source_front=x[1]+490)
    proposal, reason = ap._proposal(a, b, x, y, 48000, 1, groups[1], false_front,
                                    reserve={1})
    assert proposal is None and reason == "outside_readback"


@pytest.mark.parametrize("protected", [False, True])
def test_extra_room_for_a_join_never_takes_a_reserved_cell(monkeypatch, protected):
    from superdj import attack_preservation as ap
    rate = 48000
    a, b, x, y, groups, _ = material(rate, 4)
    # Force just the first (compact) width to have no legal joins. The
    # fallback still executes the real join quality and PCM checks.
    i = 3
    normal = ap._patch
    limit = int(.485*(x[i+1]-x[i]))

    def crowded(raw, old, center, marks, rate, **kwargs):
        if len(raw)-center <= limit:
            return None, "coherence"
        return normal(raw, old, center, marks, rate, **kwargs)

    monkeypatch.setattr(ap, "_patch", crowded)
    avoid = [i+1] if protected else []
    output, audit = review_native(a, b, x, y, rate, {i: groups[i]}, protected=avoid)
    if protected:
        assert output is b and audit["refused"] == [dict(index=i, reason="coherence")]
    else:
        assert audit["transferred"][0]["wider_join"]
        radius = round(rate*.046)
        for border in (i-1, i+1):
            t = y[border]
            assert np.array_equal(output[t-radius:t+radius], b[t-radius:t+radius])
