"""Two real handoffs, including unchanged decks and manually guarded positions.

Public data has hashes, clocks and signed observations only. This regression
checks the recorded decisions. Running the waveform detector still needs
the original prepared stereo material.
"""
import hashlib
import json
from pathlib import Path


def test_frozen_decks_keep_their_own_phase_and_guard_all_other_observations():
    data = (Path(__file__).parents[1]/"tools"/"pulse-transport-v1.json").read_bytes()
    assert hashlib.sha256(data).hexdigest() == "63c56163def0091bc86918cc15c1ac4f4c1e7c3bb887269cb4cee5248cc0f361"
    bank = json.loads(data)
    assert bank["schema"] == "transport-comparisons-v1"
    assert bank["columns"] == ["slot", "source_phase", "deck_before", "deck_after"]
    assert len(bank["pairs"]) == 2
    measured, attempted, late, fine, avoided = 0, [], [0, 0], [0, 0], 0
    for p, pair in enumerate(bank["pairs"]):
        assert [x["side"] for x in pair] == ["a", "b"]
        assert pair[0]["frames"] == pair[1]["frames"]
        assert pair[0]["clock"]["deck_frames"] == pair[1]["clock"]["deck_frames"]
        assert pair[0]["source_sha"] != pair[1]["source_sha"]
        for lane in pair:
            rate, origin, clock = lane["rate"], lane["index_origin"], lane["clock"]
            assert rate == clock["rate"] == 44100
            assert origin == 1
            packed = json.dumps(clock, sort_keys=True, separators=(",", ":")).encode()
            assert hashlib.sha256(packed).hexdigest() == lane["clock_sha"]
            n = len(clock["deck_frames"])
            assert n == len(clock["source_frames"]) == [127, 63][p]
            for key, limit in (("source_frames", "source_size"), ("deck_frames", "frames")):
                frames = clock[key]
                assert frames == sorted(set(frames)) and 0 <= frames[0] < frames[-1] < lane[limit]
            protected = set(clock["protected"])
            assert protected <= set(range(n))
            changed = {x["index"]: x for x in lane["transfers"]}
            assert not (set(changed) & protected)
            assert bool(changed) == (clock["deck_pcm"] != lane["candidate_pcm"])
            assert [dict(index=i, marks=v["marks"]) for i, v in changed.items()] == clock["groups"]
            assert len(lane["joins"]) == 2*len(changed)
            assert all(x["quality"]["passed"] for x in lane["joins"])
            for path, first, second in lane["recheck_scores"]:
                assert path[0:5:2] == ["transferred", "witnesses", "views"]
                assert path[-1] in ("gap", "score")
                assert abs(first-second) <= 2**-51
            seen = set()
            for slot, source, before, after in lane["observed"]:
                i = slot-origin
                assert 0 <= i < n and i not in seen
                seen.add(i)
                measured += 1
                if before != after:
                    attempted.append((p, lane["side"], slot, source, before, after))
                    assert changed[i]["shift"] == before-after
                    assert changed[i]["phase"] == source == after
                    assert changed[i]["output_phase"] == before
                else:
                    assert i not in changed
                if i in protected:
                    # Such anchors can target a different phase by design.
                    avoided += 1
                    continue
                for stage, phase in enumerate((before, after)):
                    delta = abs(phase-source)
                    late[stage] += int(delta*1000 > 3*rate)
                    fine[stage] += int(delta*4000 > rate)
            assert set(changed) <= seen
    assert attempted == [(0, "a", 84, -7, 127, -7), (0, "a", 124, -19, 100, -19),
                         (1, "b", 34, -283, -95, -283)]
    assert measured == 152 and avoided == 137
    assert late == [2, 0] and fine == [7, 4]


def test_all_82_transitions_compare_to_their_recorded_target_phase():
    from collections import Counter
    raw = (Path(__file__).parents[1]/"tools"/"pulse-stereo-transfers-v1.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "f6f8e5adb84187c1f2869bb37cb74e95a962ee5594d77c913f999bcec683a33f"
    bank = json.loads(raw)
    assert bank["schema"] == "recorded-stereo-transfers-v1"
    assert bank["fields"] == ["slot", "source_phase", "deck_phase", "target_phase",
                              "intent", "guards", "observed_kind", "layer_offset",
                              "other_offsets", "manual_or_ambiguous"]
    lanes = bank["lanes"]
    assert [(z["sequence"], z["side"]) for z in lanes] == [
        (n, side) for n in range(1, 83) for side in "ab"]
    assert sum(z["count"] for z in lanes) == 11040
    assert {z["meter"] for z in lanes} == {3, 4}
    totals, late, affected = Counter(), [], set()
    counts, fine = Counter(), Counter()
    for a, b in zip(lanes[::2], lanes[1::2], strict=True):
        assert a["signature"] == b["signature"] and a["excerpt"] != b["excerpt"]
        assert a["count"] == b["count"] and a["samples"] == b["samples"]
        for deck in (a, b):
            n, side = deck["sequence"], deck["side"]
            rate = deck["rate"]
            seen = set()
            for row in deck["points"]:
                slot, src, deck_phase, goal, intent, guards, kind, _, other, manual = row
                assert slot not in seen and 0 < slot < deck["count"]
                seen.add(slot)
                counts[slot%4] += 1
                totals[intent] += 1
                if intent == "native":
                    assert goal == src
                elif intent == "direct":
                    assert "d" in guards
                else:
                    assert intent == "isolated" and "x" in guards
                err = deck_phase-goal
                totals["exact"] += int(err == 0)
                if abs(err)*4000 <= rate:
                    continue
                fine[slot%4] += 1
                totals["locked"] += int(bool(guards))
                if not guards:
                    affected.add((n, side))
                    totals["drums"] += int(kind == "drums")
                    totals["companions"] += int(bool(other))
                    assert not manual
                if abs(err)*1000 > 3*rate:
                    late.append((n, side, slot, err))
    assert [counts[i] for i in range(4)] == [938, 96, 822, 190]
    assert [fine[i] for i in range(4)] == [18, 1, 20, 5]
    assert len(affected) == 20
    assert totals == dict(native=1889, isolated=117, direct=40, exact=1789,
                          locked=7, drums=33, companions=6)
    assert late == [(28, "a", 84, 134), (43, "b", 34, 188)]
