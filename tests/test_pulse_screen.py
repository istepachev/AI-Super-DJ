import copy

import pytest

from superdj.pulse_clock import subdivision_guides
from superdj.pulse_screen import screen_pair
from tools.review_source_pulses import review_request


def source(role, q, offsets, meter=4):
    rows, points = [], []
    start = q[0]-4000
    for i, g in enumerate(subdivision_guides(q)):
        g = int(g)
        dt = offsets.get(i)
        frame = None if dt is None else g + dt
        points.append(dict(slot=i, guide=g, frame=frame, subdivision=i % 4, reason='test'))
        rows.append(dict(slot=i, guide=g-start, frame=None if dt is None else frame-start,
                         event=None if dt is None else dict(offset=dt)))
    return dict(schema="native-pulse-review-v1", source_sha256=("a" if role=="tail" else "b")*64,
                rate=48000, beats_per_bar=meter, role=role, quarter_frames=q, points=points,
                contexts=[dict(start=start, stop=q[-1]+1, rows=rows)])


def test_pair_projected_on_tempo_change_and_both_meters():
    q = [10000,34000,58000,82000]
    left = source("tail", q, {0:-3,1:-85,2:0,3:1,4:-8,5:4,6:-16,7:12}, 3)
    right = source("head", q, {0:0,1:125,2:0,3:-1,4:4,5:-3,6:-16,7:0})
    clock = [0,24000,54000,77000]
    snap = copy.deepcopy([left,right])
    result = screen_pair(left,right,clock)
    assert snap == [left,right]
    assert result["advisory_only"] and not result["combined_wave_checked"]
    assert result["paired"]==7 and result["slots"]==12
    assert result["outside_map_a"]==[0] and 0 in result["unknown_a"]
    assert result["check_slots"]==[1]
    assert result["above_250us"]==[1,4,7]
    assert result["off_clock_250us_a"]==[1,6,7] and result["off_clock_250us_b"]==[1,6]
    assert result["offsets_us"][0]==[1,-1770.833,2604.167,4375.]
    assert result["offsets_us"][3]==[4,-166.667,104.167,270.833]
    assert [r["paired"]for r in result["by_division"]]==[1,2,2,2]
    assert [r["paired"]for r in result["by_third"]]==[3,4,0]


def test_clipped_and_secondary_only_never_supply_pair():
    q = [24000,48000]
    a = source("tail",q,{1:5})
    b = source("head",q,{1:5,3:0})
    a["points"][1]["frame"] = None
    a["contexts"][0]["rows"][1]["clipped"] = True
    a["secondary_onsets"] = [dict(slot=3,frame=42000)]
    pair = screen_pair(a,b,q)
    assert pair["paired"] == 0 and pair["max_gap_us"] is None
    assert pair["unknown_a"]==[0,1,2,3] and pair["unknown_b"]==[0,2]


def test_consensus_and_odd_clock_use_relative_integer_arithmetic():
    q = [10001,34003]
    a = source("tail",q,{1:0,2:0,3:0})
    b = source("head",q,{1:0,2:0,3:0})
    for k in (21,61):
        crop = copy.deepcopy(a["contexts"][0])
        crop["start"] += k
        for row in crop["rows"]:
            row["guide"] -= k
            if row["frame"] is not None:
                row["frame"] -= k
        a["contexts"].append(crop)
    pair = screen_pair(a,b,[10**15+1,10**15+24003])
    assert pair["offsets_us"] == [[i,0.,0.,0.] for i in [1,2,3]]


@pytest.mark.parametrize("error", ["repeat","rate","role","guide","slot","frame","short",
                                    "fraction","bool","event","assignment","no_evidence"])
def test_malformed_pair_cannot_report_success(error):
    q = [24000,48000]
    a = source("tail",q,{1:5})
    b = source("head",q,{1:5})
    target = q.copy()
    if error=="repeat": b["source_sha256"] = a["source_sha256"]
    if error=="rate": b["rate"] = 44100
    if error=="role": b["role"] = "tail"
    if error=="guide": a["points"][1]["guide"] += 1
    if error=="slot": a["contexts"][0]["rows"][1]["slot"] = 2
    if error=="frame": a["points"][1]["frame"] += 1
    if error=="short": target.append(72000)
    if error=="fraction": target[0] = 100.25
    if error=="bool": target[0] = True
    if error=="event": b["contexts"][0]["rows"][1]["event"] = None
    if error=="assignment": b = source("head",q,{1:-3000})
    if error=="no_evidence": b["contexts"] = []
    with pytest.raises(ValueError):
        screen_pair(a,b,target)


def test_cli_validates_roles_before_starting_a_separator(monkeypatch):
    from tools import review_source_pulses as tool
    q = [24000,48000]
    a,b = source("tail",q,{1:-85}),source("head",q,{1:125})
    for side in (a,b):
        side["drums"]="drums.wav"
    spec = dict(outgoing=a,incoming=b,target_quarter_frames=q)
    calls=[]
    def measure(side, **_):
        calls.append(side["role"])
        assert side["target_quarter_frames"]==q
        return side
    monkeypatch.setattr(tool,"review",measure)
    with pytest.raises(ValueError):
        review_request(dict(spec,incoming=a))
    with pytest.raises(ValueError):
        review_request(dict(spec,outgoing=dict(a,target_quarter_frames=q)))
    assert not calls
    assert review_request(spec)["metrics"]["check_slots"]==[1]
    assert calls==["tail","head"] and "target_quarter_frames" not in a


def repeated_source(role, grid, values):
    deck = source(role, grid, {k: v[0] for k, v in values.items()})
    first = deck["contexts"][0]
    for j in range(1, 5):
        start = first["start"]+j*80
        rows = []
        for i, original in enumerate(first["rows"]):
            tick = original["guide"]+first["start"]-start
            dt = values[i][j] if i in values else None
            rows.append(dict(slot=i, guide=tick, frame=tick+dt if dt is not None else None,
                             event=dict(offset=dt) if dt is not None else None))
        deck["contexts"].append(dict(start=start, stop=first["stop"], rows=rows))
    deck["phase_probe"] = dict(
        status="measured", rate=48000, shift_samples=[-498, 498],
        cells=[dict(slot=r["slot"], original=r["frame"], earlier=r["frame"],
                    later=r["frame"], status="stable" if r["frame"] is not None else "absent")
               for r in first["rows"]])
    from superdj.pulse_consensus import context_consensus
    for p,r in zip(deck["points"], context_consensus(deck["contexts"], 48000)):
        p["frame"] = r["frame"]
    return deck


def test_disjoint_or_ambiguous_intervals_at_both_thresholds():
    grid = [24000, 48000, 72000]
    a = repeated_source("tail", grid, {k:[0]*5 for k in range(8)})
    b = repeated_source("head", grid, {
        0:[0]*5, 1:[12]*5, 2:[12,10,13,12,12], 3:[13]*5,
        4:[-144]*5, 5:[-145]*5, 6:[-144,-144,-146,-143,-144], 7:[0,0,0,None,None]})
    before = copy.deepcopy([a,b])
    projected = screen_pair(a,b,[0,24000,48000])
    summary = projected["corroborated"]
    assert before == [a,b]
    assert summary["advisory_only"] and not summary["combined_wave_checked"]
    assert summary["paired_by_division"] == [2,2,2,1]
    result = summary["incoming_minus_outgoing"]
    assert result["at_250us"] == dict(outside=[3,4,5,6], straddles=[2])
    assert result["at_3000us"] == dict(outside=[5], straddles=[6])
    assert result["unverified"] == [7] and 7 not in projected["unknown_b"]
    # A fake summary must not fill a phase gap.
    b["repeatability"] = a["repeatability"] = {"status":"measured"}
    del b["phase_probe"]
    info = screen_pair(a,b,[0,24000,48000])["corroborated"]
    assert info["incoming_status"] == "missing_phase_evidence"
    assert info["incoming_minus_outgoing"]["measured"] == 0


def test_interval_crosses_a_rate_change_or_a_crop_boundary():
    grid = [24000,48000,72000]
    a = repeated_source("tail", grid, {0:[0]*5, 4:[-5,0,0,5,0]})
    b = repeated_source("head", grid, {0:[0,-1,0,1,1], 4:[0]*5})
    # Fractional arithmetic uses the previous tempo for a negative offset.
    result = screen_pair(a,b,[10**15,10**15+48000,10**15+60000])
    summary = result["corroborated"]["incoming_minus_outgoing"]
    assert result["paired"]==2
    assert summary["signed_intervals_us"] == [[4,-52.083,208.333]]
    assert 0 in summary["unverified"]


@pytest.mark.parametrize("meter", [3, 4])
def test_supplied_subdivisions_preserve_measured_time_and_independent_target(meter):
    q = [10001+24000*i for i in range(meter+1)]
    a = source("tail", q, {1: 9, 2: 17}, meter)
    b = source("head", q, {1: -9, 2: 19}, meter)
    first = screen_pair(a, b, q)
    clock = subdivision_guides(q).tolist()
    for deck, delta in [(a, 9), (b, -9)]:
        deck["subdivision_frames"] = clock.copy()
        deck["subdivision_frames"][1] += delta
        deck["points"][1]["guide"] += delta
        row = deck["contexts"][0]["rows"][1]
        row["guide"] += delta
        row["event"]["offset"] -= delta
    # Neither guide can turn the physical 18-sample mismatch into a match.
    assert screen_pair(a, b, q) == first
    clock[1] += 9
    clock[2] += 18
    shared = screen_pair(a, b, q, target_subdivision_frames=clock)
    assert shared["target_subdivision_frames"] == clock
    assert shared["offsets_us"][0] == [1, 0., -375., -375.]
    assert shared["offsets_us"][1] == [2, -20.833, 20.833, 41.667]
    assert shared["above_250us"] == [1]
    a["subdivision_frames"][1] += 1
    with pytest.raises(ValueError):
        screen_pair(a, b, q, target_subdivision_frames=clock)


def test_validate_subdivision_positions_before_reading_any_audio():
    q = [10000, 34000, 58000]
    ticks = subdivision_guides(q).tolist()
    for i, bad in [(0, 10001), (3, 34000), (1, 13000), (1, 19000), (2, -1),
                   (2, True), (2, 22000.), (2, 2**64), (7, 58000)]:
        change = ticks.copy()
        change[i] = bad
        with pytest.raises(ValueError):
            subdivision_guides(q, subdivision_frames=change)
    for partial in (ticks[:-1], ticks+[58000], [ticks]):
        with pytest.raises(ValueError):
            subdivision_guides(q, subdivision_frames=partial)
    assert subdivision_guides(q, subdivision_frames=ticks).tolist() == ticks
