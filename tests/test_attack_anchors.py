"""Source-clock targets for uneven rhythms and multitrack attacks."""
from copy import deepcopy

import pytest

from superdj.attack_anchors import propose
from tools.benchmark_source_controls import cases, compare, masters, read_bank


def test_all_11040_controls_match_the_actual_recording():
    inputs = read_bank()
    refs = cases()[0]
    rendered = masters()
    result = compare(inputs, refs, rendered)
    assert result["changed"] == []
    assert result["counts"] == dict(decks=164, selected=2754, exact_already=20, extra_repetition=81)
    assert sum(result["decisions"].values()) == 11040
    assert [r["drums"] for r in result["roles"]] == [2204, 423, 1675, 666]
    assert [r["unconfirmed"] for r in result["roles"]] == [518, 2310, 1041, 2047]
    assert result["missing_quarter_reasons"] == {
        "low_drum_energy": 367, "no_verified_rise": 143, "boundary": 8}
    assert [sum(r.values()) for r in result["roles"]] == [2760]*4
    old = inputs[0]["cells"][1][11]
    inputs[0]["cells"][1][11] += 1
    assert compare(inputs, refs, rendered)["changed"][0][:5] == [1, "a", 1, old, old+1]


def fixture(shifts, rate=48000, origin=914, meter=3):
    clock = [origin+(i+1)*round(rate*.14) for i in range(8*meter+1)]
    hits, choices = [], []
    for i, guide in enumerate(clock[:-1]):
        d = shifts.get(i)
        t = guide-origin
        h = dict(slot=i, guide=t)
        if d is not None:
            h.update(event=dict(method="recurrent", offset=d), frame=t+d)
        hits.append(h)
        choices.append(dict(slot=i, guide=t, status="unchanged", first=h.get("frame")))
    return clock, [p-origin for p in clock], hits, choices, rate


@pytest.mark.parametrize("rate", [32000, 44100, 48000, 96000])
@pytest.mark.parametrize("meter", [3, 4])
@pytest.mark.parametrize("direction", [-1, 1])
def test_shift_only_an_independently_repeated_interior_position(rate, meter, direction):
    d = round(rate*.007)*direction
    shifts = {1: d, 5: d+rate//4000, 9: d, 17: d}
    args = fixture(shifts, rate, meter=meter)
    old = deepcopy(args)
    plan = propose(*args, origin=914)
    assert args == old and plan["advisory_only"] and not plan["playback_changed"]
    assert plan["repeated"] == [[i, list(shifts)] for i in shifts]
    assert plan["source_frames"] == [v+shifts.get(i, 0) for i, v in enumerate(args[0])]
    assert plan["target_frames"] == args[1]
    assert not propose(*args, origin=914, protected=[5])["selected"]
    shifts[5] += 1
    assert not propose(*fixture(shifts, rate, meter=meter), origin=914)["selected"]


def test_keep_native_swing_chords_endpoints_and_prior_edits():
    x, y, hits, focus, rate = fixture({0: 160, 1: 30, 2: 40, 3: -15, 4: 210, 5: 31, 6: 70,
                                     7: -720, 8: -80, 9: 110, 10: -35, 11: -170})
    hits[2]["event"]["close_pair"] = True
    hits[3]["secondary_onsets"] = [{"frame": hits[3]["frame"]+50}]
    hits[4]["manual"] = True
    hits[5]["event"]["locked"] = True
    hits[6]["event"]["clipped"] = True
    focus[8].update(status="paired_review", first=hits[8]["frame"]+13)
    focus[9].update(status="paired_review", first=hits[9]["frame"]+12)
    p = propose(x, y, hits, focus, rate, origin=914, protected=[11])
    assert [item[0] for item in p["selected"]] == [1, 9, 10]
    assert p["decisions"][:12] == [
        "opening", "supported", "competing", "competing", "protected", "protected",
        "clipped", "native_phase", "different_instrument", "supported", "supported", "protected"]


def test_single_guide_cannot_claim_a_cycle_and_no_local_speed_spike():
    x, y, hits, choices, rate = fixture({1: -280, 2: 280, 3: 311})
    y = [i*6650 for i in range(len(x))]
    # Two allowed displacements can together exceed the local ratio bound.
    x = [v if i < 2 else v+110 for i, v in enumerate(x)]
    for i in range(2, len(hits)):
        for t in (hits[i], choices[i]):
            t["guide"] += 110
        if hits[i].get("event"):
            hits[i]["frame"] += 110
            choices[i]["first"] += 110
    p = propose(x, y, hits, choices, rate, origin=914)
    assert p["decisions"][1:4] == ["supported", "stretch", "no_repeated_phase"]


@pytest.mark.parametrize("error", ["origin", "tick", "fraction", "length", "short", "offset", "mask"])
def test_input_validation(error):
    x, y, hits, choices, rate = fixture({1: 30})
    if error == "tick":
        choices[0]["slot"] = 1
    if error == "fraction":
        hits[1]["frame"] += .25
    if error == "length":
        choices.pop()
    if error == "short":
        y[1] = y[0]+1
    if error == "offset":
        hits[1]["frame"] += 1
    with pytest.raises(ValueError):
        propose(x, y, hits, choices, rate, origin=0 if error == "origin" else 914,
                protected=[1, 1] if error == "mask" else ())
