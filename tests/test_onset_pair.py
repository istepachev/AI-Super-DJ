"""An apparently perfect single deck can disrupt the two-deck rhythm."""
from fractions import Fraction
from itertools import product
from copy import deepcopy

import pytest

from superdj import onset_pair as timing, onset_subset as safe
from superdj.onset_clock import inspect_controls
from tools import benchmark_pair_controls as frozen


def lane(offsets, changes, *, base=12000, step=6000):
    cells = []
    x = []
    for i, dt in enumerate(offsets):
        tick = base+i*step
        delta = dt if i in changes else 0
        cells.append([tick, "unconfirmed" if dt is None else "drums", dt, delta])
        x.append(tick+delta)
    return cells, x+[base+len(offsets)*step]


def test_simultaneous_alignment_can_be_lost_with_a_single_change():
    y = [0, 6000, 12000, 18000, 24000]
    a = lane([-123, -284, None, 12], [1])
    b = lane([0, -291, None, 0], [])
    plan = timing.compare_controls(a, b, y, 48000)
    assert plan["observations"]["b_minus_a"]["phases"] == [None, [[-7, 1], [-291, 1]],
                                                          None, [[-12, 1], [-12, 1]]]
    assert plan["observations"]["b_minus_a"]["counts"]["lost"] == 1
    assert 1 in plan["check_slots"] and not plan["combined_wave_checked"]
    fixed = safe.shortlist(a, b, y, 48000)
    assert fixed["omitted"] == {"a": [1], "b": []}
    assert fixed["forecast"]["observations"]["b_minus_a"]["counts"]["lost"] == 0
    assert not fixed["playback_changed"] and not fixed["combined_wave_checked"]


def test_previous_interval_used_for_early_attack_one_sample_beyond_boundary():
    a = lane([0, 155, -12, None], [1])
    b = lane([None, 0, None, 0], [])
    result = timing.compare_controls(a, b, [0, 6000, 12000, 18000, 24000], 48000)
    old, new = result["observations"]["a"]["phases"][2]
    assert old == [-12, 1]
    assert Fraction(*new) == Fraction(-72000, 5845)
    assert result["observations"]["a"]["counts"]["lost"] == 1
    assert 2 in result["check_slots"]


def objective(result, bounded):
    exact = close = paired = 0
    for series, values in result["observations"].items():
        for w in values["phases"]:
            if w is None:
                continue
            x, y = [abs(Fraction(*p)) for p in w]
            if ((x <= 12 < y) or (x <= 144 < y) or
                    (bounded and x > 144 and y > x+12)):
                return
            exact += y <= 12
            close += y <= 144
            paired += series == "b_minus_a" and y <= 12
    return exact, close, paired, sum(map(len, result["shifted"].values()))


@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize("left,right", [
    ([0, 96, 123, 80], [0, 94, 125, -51]),
    ([0, 35, -133, 34], [0, 162, 34, -122]),
    ([0, -122, -127, -143], [0, -134, 87, -143]),
])
def test_dynamic_search_agrees_with_every_possible_subset(left, right, bounded):
    grid = [56, 6055, 12056, 18055, 24054]
    ref = []
    for bits in product([False, True], repeat=5):
        a = lane(left, [k+1 for k in range(3) if bits[k]])
        b = lane(right, [k+1 for k in range(2) if bits[3+k]])
        result = objective(timing.compare_controls(a, b, grid, 48000), bounded)
        if result is not None:
            ref.append(result)
    chosen = safe.shortlist(lane(left, [1, 2, 3]), lane(right, [1, 2, 3]), grid,
                            48000, veto=((), [3]), bounded=bounded)
    assert objective(chosen["forecast"], bounded) == max(ref)
    assert 3 in chosen["omitted"]["b"]


@pytest.mark.parametrize("error", ["opening", "mismatch", "closing", "unsupported",
                                  "veto", "order", "bool", "role", "beyond", "width"])
def test_no_fabricated_timing_or_controls(error):
    grid = [0, 6000, 12000, 18000, 24000]
    x = lane([45, 70, 0, -30], [1])
    y = lane([0, 1, None, 0], [])
    veto = ((), ())
    if error == "opening":
        x = lane([45, 70, 0, -30], [0])
    if error == "mismatch":
        x[1][1] += 1
    if error == "closing":
        x[1].pop()
    if error == "unsupported":
        x[0][1][2] = 50
    if error == "veto":
        veto = ((), [4])
    if error == "order":
        grid[2] = grid[1]
    if error == "bool":
        grid[2] = True
    if error == "role":
        x[0][1][1] = "bass"
    if error == "beyond":
        x = lane([0, 553, None, 0], [1])
    if error == "width":
        x = lane([0, 3000, None, 0], [])
    with pytest.raises(ValueError):
        safe.shortlist(x, y, grid, 48000, veto=veto)


def review(role, meter, offset):
    rate = 48000
    passes, views = [], []
    ticks = [48000+6000*i for i in range(13)]
    target = [200+i*5999 for i in range(13)]
    for c in range(5):
        start = c*1103
        scan = dict(start=start, stop=ticks[-1]+100+7*c)
        view = dict(scan)
        scan["rows"], view["cells"] = [], []
        for i, guide in enumerate(ticks[:-1]):
            point = dict(slot=i, guide=guide-start)
            hit = dict(point, frame=guide-start+offset, event=dict(method="tap", offset=offset))
            scan["rows"].append(hit)
            view["cells"].append(dict(point, status="unchanged", first=hit["frame"]))
        passes.append(scan)
        views.append(view)
    points = [dict(slot=i, guide=t, frame=t+offset, subdivision=i % 4, reason="original")
              for i, t in enumerate(ticks[:-1])]
    ctrl = inspect_controls(ticks, target, passes, views, points, rate)
    phase = dict(status="measured", shift_samples=[-498, 498], window_start_frame=0, rate=rate,
                 cells=[dict(slot=i, earlier=t+offset, original=t+offset, later=t+offset,
                             status="stable", span_samples=0) for i, t in enumerate(ticks[:-1])])
    data = dict(role=role, beats_per_bar=meter, control_preview=ctrl, rate=rate, points=points,
                source_sha256=("a" if role == "head" else "b")*64, quarter_frames=ticks[::4],
                contexts=passes, phase_probe=phase, schema="native-pulse-review-v1")
    return data, target


def test_control_preview_respects_all_three_probes_and_unknowns():
    a, y = review("tail", 3, 104)
    b, _ = review("head", 4, 61)
    original = deepcopy((a, b))
    first = timing.inspect_pair(a, b, y[::4], target_subdivision_frames=y[:-1])
    assert (a, b) == original and first["probe_complete"]
    assert first["guarded"]["omitted"] == {"a": [], "b": []}
    cell = a["phase_probe"]["cells"][2]
    cell.update(earlier=cell["original"]-11, span_samples=11)
    a["contexts"][-1]["rows"][2]["frame"] += 4
    a["contexts"][-1]["rows"][2]["event"]["offset"] += 4
    changed = timing.inspect_pair(a, b, y[::4])
    assert changed["unstable_probes"]["a"] == [2]
    assert 2 in changed["guarded"]["omitted"]["a"]
    a["phase_probe"] = None
    status = timing.inspect_pair(a, b, y[::4])
    assert not status["probe_complete"] and "guarded" not in status


@pytest.mark.parametrize("error", ["time", "shift", "start", "veto", "marks", "sample", "alias"])
def test_evidence_from_another_clock_is_refused(error):
    a, y = review("tail", 3, -107)
    b, _ = review("head", 4, 61)
    if error == "time":
        a["phase_probe"]["cells"][2]["original"] += 1
    if error == "shift":
        a["phase_probe"]["shift_samples"][0] += 1
    if error == "start":
        a["phase_probe"]["window_start_frame"] += 1
    if error == "veto":
        a["control_preview"]["vetoes"].append([2, "competing"])
    if error == "marks":
        a["control_preview"]["selected"].pop()
    if error == "sample":
        a["control_preview"]["source_frames"][2] += 1
    if error == "alias":
        a["source_sha256"] = b["source_sha256"]
    with pytest.raises(ValueError):
        timing.inspect_pair(a, b, y[::4])


def test_historical_pair_plans_preserve_completed_cells():
    stats = frozen.score(frozen.baseline.read_bank())
    assert stats["advisory_only"] and not stats["playback_changed"]
    before, mid, guarded = [stats["forecasts"][k] for k in
                            ("proposed", "preserve_thresholds", "bounded")]
    assert before["deck"]["measured"] == 5047 and before["pair"]["measured"] == 1450
    assert before["deck"]["lost"] == 1 and before["pair"]["lost"] == 5
    assert mid["pair"]["on_grid"] == 518
    assert guarded["pair"]["on_grid"] == 494
    for version in (mid, guarded):
        assert version["deck"]["lost"] == version["pair"]["lost"] == 0
        assert version["deck"]["unknown"] == 5993 and version["pair"]["unknown"] == 4070
    assert stats["totals"]["proposed"]["shifted"] == 2734
    assert stats["totals"]["bounded"]["shifted"] == 2304
    previous = stats["history_old_clock_only"]
    assert previous["alert"]["transport_over_3ms"] == 42
    assert previous["remaining"]["transport_over_3ms"] == 6


def test_bass_is_not_a_paired_drum_witness():
    a, b = [lane([0, 84, None, 7], []) for _ in range(2)]
    a[0][1][1] = "bass"
    y = [0, 6000, 12000, 18000, 24000]
    info = safe.shortlist(a, b, y, 48000)["forecast"]["observations"]
    assert info["b_minus_a"]["phases"][1] is None
    assert info["a"]["phases"][1] and info["b"]["phases"][1]
