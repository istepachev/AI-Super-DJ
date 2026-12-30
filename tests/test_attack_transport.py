"""Known signed transfers on both channels and every interior subdivision."""
from copy import deepcopy
import json

import numpy as np
import pytest

from superdj.attack_transport import _alternative, _blend, _check_transfer, review_transport
from superdj.sample_locked_deck import locate_preserved_attack


def _beats(rate, quarters, cells):
    # Different source and deck clocks. Do not prescribe a beat time or
    # require the original performer to have played on the beat.
    count = quarters*4
    rng = np.random.default_rng(108)
    src = np.rint(rate*(.14+np.arange(count)*.123)).astype(int)
    dst = np.rint(rate*(.11+np.arange(count)*.137)).astype(int)
    source = np.zeros((int(src[-1]+.17*rate), 2), np.float32)
    output = np.zeros((int(dst[-1]+.21*rate), 2), np.float32)
    phases = {}
    for i, shift in cells.items():
        phase = round(rate*(.002 if i % 2 else -.0035))
        phases[i] = phase
        length = round(.013*rate)
        wave = rng.choice([-.115, .115], size=length)
        stereo = np.column_stack((wave, wave*(-1. if i % 2 else .65)))
        for audio, start in ((source, src[i]+phase), (output, dst[i]+phase+shift)):
            audio[start:start+length] = stereo
    return source, output, src, dst, phases


@pytest.mark.parametrize("rate", [44100, 48000, 96000])
@pytest.mark.parametrize("meter", [3, 4])
def test_all_groups_keep_source_phase_and_shift_stereo_together(rate, meter):
    changes = {i: round((.0028 if i % 2 else -.0042)*rate) for i in range(4*meter)}
    source, deck, x, y, phases = _beats(rate, meter, changes)
    prior = deck.copy()
    groups = {i: [phase] for i, phase in phases.items()}
    snapshot = deepcopy(groups)
    result, report = review_transport(source, deck, x, y, rate, groups)
    assert groups == snapshot and np.array_equal(deck, prior)
    assert report["candidate_only"] and not report["cleared"] and not report["refused"]
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert {row["index"]: row["shift"] for row in report["transferred"]} == changes
    assert report["joins"] and all(j["quality"]["passed"] for j in report["joins"])
    radius = round(rate*.004)
    for i, shift in changes.items():
        at = y[i]+phases[i]
        ref = deck[at+shift-radius:at+shift+radius]
        assert locate_preserved_attack(result, ref, at, round(.012*rate)) == at
        new = report["verified"][i]
        assert new["offset"] == new["source_front"]-x[i]
        assert abs(new["offset"]-phases[i]) <= 1
        assert new["offset"] != 0
    assert len(result) == len(deck)
    assert np.array_equal(result[:radius], deck[:radius])
    assert np.array_equal(result[-radius:], deck[-radius:])


def test_close_companion_is_not_split_or_moved_independently():
    rate = 44100
    source, deck, x, y, phases = _beats(rate, 4, {3: 134, 4: 0})
    phase = phases[3]
    for earlier in (-735, -1434):
        a, b = source.copy(), deck.copy()
        wave = np.random.default_rng(3611).normal(0., .04, (165, 2))
        left = x[3]+earlier
        right = y[3]+earlier+134
        a[left:left+len(wave)] = b[right:right+len(wave)] = wave
        moved, report = review_transport(a, b, x, y, rate, {3: [earlier, phase]})
        assert [p["shift"] for p in report["transferred"]] == [134]
        for offset in (earlier, phase):
            k = y[3]+offset
            assert np.array_equal(moved[k-120:k+180], b[k-120+134:k+180+134])
        assert np.array_equal(moved[y[4]-200:y[4]+450], b[y[4]-200:y[4]+450])
        # A confidently different shift on the earlier attack vetoes the group.
        b[right:right+len(wave)] = 0
        b[right-190:right-190+len(wave)] = wave
        kept, blocked = review_transport(a, b, x, y, rate, {3: [earlier, phase]})
        assert kept is b and blocked["refused"][0]["reason"] == "conflicting_or_weak"


def test_whole_group_is_guarded_on_manual_timing_silence_and_exact_delays():
    source, deck, x, y, phases = _beats(48000, 4, {1: 134, 2: 12, 3: -155, 4: 0})
    result, report = review_transport(source, deck, x, y, 48000,
                                      {1: [phases[1]], 2: [phases[2]], 4: [0], 5: [0]},
                                      protected=[1])
    assert result is deck and report["transferred"] == []
    assert [row["reason"] for row in report["refused"]] == [
        "protected", "within_250us", "within_250us", "unmeasured"]


def test_a_rejected_join_has_to_find_a_safe_window_or_abstain():
    rate = 48000
    # Constant anti-phase over the entire interval makes every blend fail.
    grid = np.arange(6000)
    x = .4*np.sin(np.pi*grid/210)
    wave = np.column_stack((x, -x)).astype("float32")
    assert _alternative(wave, 600, 5400, rate, 576, 0, 210) is None
    # A quiet, aligned region supplies an independent safe centre.
    wave[2670:3710] = .02
    result = _alternative(wave, 600, 5400, rate, 576, 0, 210)
    assert result is not None
    k, segment, proof = result
    assert k >= 600+round(.040*rate)
    assert k+len(segment) <= 5400-round(.040*rate)
    assert proof["passed"] and proof["after"] >= .75*proof["before"][0]


def test_empty_or_malformed_requests_never_become_automatic_corrections():
    source, deck, x, y, _ = _beats(48000, 3, {2: 133})
    for groups in ({2: []}, {-1: [0]}, {2: [2000]}, {1: [False]}, {False: [1]}):
        with pytest.raises(ValueError):
            review_transport(source, deck, x, y, 48000, groups)
    with pytest.raises(ValueError):
        review_transport(deck, deck, y, y, 48000, {2: [30]})
    with pytest.raises(ValueError):
        review_transport(source, deck, x[:-1], y, 48000, {})
    with pytest.raises(ValueError):
        review_transport(source, deck, x, y[::-1], 48000, {})
    with pytest.raises(ValueError):
        review_transport(source, deck, x, y, 48000, {}, protected={len(x)})
    assert review_transport(source, deck, x, y, 48000, {})[0] is deck
    for channel in (0, 1):
        for which in (0, 1):
            audio = [source.copy(), deck.copy()]
            audio[which][0, channel] = np.nan
            with pytest.raises(ValueError):
                review_transport(*audio, x, y, 48000, {2: [30]})


@pytest.mark.parametrize("phase", [0, 120])
def test_retry_erases_old_crossfade_and_keeps_guards(phase):
    rate = 48000
    anchors = [(4000, 4000), (10710, 10500), (16900, 16900)]
    samples = np.arange(21100)
    signal = .46*np.sin(np.pi*samples/105)
    signal[6200:8090] = .019*np.sin(np.pi*(samples[6200:8090]+phase)/210)
    wave = np.column_stack((signal, -signal)).astype("float32")
    saved = wave.copy()
    result, joins = _blend(wave, rate, anchors)
    assert np.array_equal(wave, saved)
    left, right = joins
    old = left["previous"]
    assert not old["quality"]["passed"]
    assert old["quality"]["after"] < .49*old["quality"]["before"][0]
    assert left["quality"]["passed"]
    assert left["quality"]["after"] >= .75*left["quality"]["before"][0]
    start, end = left["start_frame"], left["end_frame"]
    assert end-start == old["end"]-old["start"]
    assert (start < old["start"]) == (phase == 0)
    assert np.array_equal(result[:start], saved[:start])
    stop = right["start_frame"]
    assert np.array_equal(result[end:stop], saved[end+210:stop+210])
    guard = round(.04*rate)
    for seen, dest in anchors:
        assert np.array_equal(result[dest-guard:dest+guard], saved[seen-guard:seen+guard])


def test_rejected_region_can_never_leak_from_tentative_batch():
    rate = 48000
    source, deck, x, y, phases = _beats(rate, 3, {1: 119, 8: 210})
    t = np.arange(y[7]+1920, y[8]-1920)
    v = .4*np.sin(np.pi*t/210)
    deck[t] = np.column_stack((v, -v))
    groups = {i: [k] for i, k in phases.items()}
    result, report = review_transport(source, deck, x, y, rate, groups)
    assert report["refused"] == [dict(index=8, reason="unsafe_join")]
    assert [(z["index"], z["shift"]) for z in report["transferred"]] == [(1, 119)]
    assert np.array_equal(deck[y[6]:], result[y[6]:])
    control, _ = review_transport(source, deck, x, y, rate, {1: groups[1]})
    assert np.array_equal(result, control)


def test_one_changed_sample_in_either_channel_fails_round_trip():
    source, deck, x, y, phases = _beats(48000, 4, {3: -114})
    groups = {3: [phases[3]]}
    moved, report = review_transport(source, deck, x, y, 48000, groups)
    check = (48000, y, {3: -114}, groups, report["original"])
    assert _check_transfer(deck, moved, *check)
    for index in (0, len(deck)-1, y[2], y[3]+phases[3]+239, y[4]):
        for lane in (0, 1):
            altered = moved.copy()
            altered[index, lane] += .003
            assert not _check_transfer(deck, altered, *check)


def test_public_review_matches_direct_pcm_and_never_replaces_deck(tmp_path, monkeypatch, capsys):
    import soundfile as sf
    from tools import review_deck_transport as tool
    rate = 44100
    source, deck, x, y, phases = _beats(rate, 4, {7: 134})
    clock = dict(schema="interior-clock-v1", source_pcm=tool.pcm_id(source),
                 deck_pcm=tool.pcm_id(deck), rate=rate,
                 source_frames=x.tolist(), deck_frames=y.tolist(),
                 groups=[dict(index=7, marks=[phases[7]])], protected=[])
    folder = tmp_path/"output"
    folder.mkdir()
    raw, rendered, plan = [tmp_path/p for p in ("src.wav", "deck.wav", "clock.json")]
    for path, data in ((raw, source), (rendered, deck)):
        sf.write(path, data, rate, subtype="FLOAT")
    plan.write_text(json.dumps(clock), encoding="utf-8-sig")
    monkeypatch.setattr(tool, "workstation_policy",
                        lambda: dict(storage_root=str(folder), storage_max_gb=1))
    original = raw.read_bytes(), rendered.read_bytes()
    argv = ["--source", str(raw), "--deck", str(rendered), "--clock", str(plan)]
    assert tool.run(argv) == 0
    dry = json.loads(capsys.readouterr().out)
    assert not list(folder.iterdir()) and not dry["preview_written"]
    assert dry["candidate_only"] and not dry["cleared"]
    assert dry["transferred"][0]["shift"] == 134
    out = folder/"preview.wav"
    written = argv+["--preview", str(out)]
    assert tool.run(written) == 0
    proof = json.loads(capsys.readouterr().out)
    assert proof == dict(dry, preview_written=True)
    data, r = sf.read(out, dtype="float32")
    assert r == rate and tool.pcm_id(data) == proof["candidate_pcm"]
    assert proof["candidate_pcm"] != proof["deck_pcm"]
    with pytest.raises(ValueError, match="new WAV"):
        tool.run(written)
    assert original == (raw.read_bytes(), rendered.read_bytes())
    # If a manual clock is protected, neither the CLI nor a direct caller
    # should silently write the unchanged deck as a successful preview.
    plan.write_text(json.dumps(dict(clock, protected=[7])), encoding="utf-8")
    refused = folder/"manual.wav"
    assert tool.run(argv+["--preview", str(refused)]) == 1
    assert not refused.exists()
    assert json.loads(capsys.readouterr().out)["refused"][0]["reason"] == "protected"
    with pytest.raises(ValueError, match="other PCM"):
        tool.verify(source[::-1], deck, rate, clock)
    with pytest.raises(ValueError, match="sample rate"):
        tool.verify(source, deck, 48000, clock)
    with pytest.raises(ValueError, match="duplicate"):
        tool.verify(source, deck, rate, dict(clock, groups=clock["groups"]*2))
    with pytest.raises(ValueError, match="Incomplete"):
        tool.verify(source, deck, rate, dict(clock, phantom_field=True))
    with pytest.raises(ValueError, match="complete verified"):
        tool.write_preview(refused, deck, rate, proof)
    assert not refused.exists()
