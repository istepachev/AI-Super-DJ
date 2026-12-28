import json

import numpy as np
import pytest

from superdj.pulse_texture import recurring_texture


def fixture(meter=4, rate=48000, change=0, variant="source", part=0):
    # A repeated burst with gradual 6 ms attack and independent background.
    quarters = np.rint(rate * (.3+.30*np.arange(23*meter))).astype(int)
    rng = np.random.default_rng(411)
    source = rng.normal(0., .0002, (quarters[-1]+round(.4*rate), 2)).astype("f4")
    test = 11*meter
    grid = np.rint(quarters[test]+np.arange(4*meter)*.075*rate).astype(int)
    t = np.arange(round(.040*rate))/rate
    rise = np.minimum(t/.006, 1)
    env = rise**2*np.exp(-np.maximum(t-.006, 0.)/.006)
    wave = rng.normal(size=(len(t), 1))*env[:, None]*np.array([[.15, -.08]])
    for k in range(0, len(quarters), meter):
        centre = quarters[k]
        if k == test:
            centre = grid[part]+change
            if variant == "empty":
                continue
        start = centre-round(.005*rate)
        source[start:start+len(t)] += (1+k/len(quarters))*wave
    return source, grid, quarters


@pytest.mark.parametrize("rate,meter,part", [(16000, 3, 0), (44100, 4, 1), (48000, 3, 2), (96000, 4, 3)])
def test_held_out_bar_exact_shift_and_origin(rate, meter, part):
    shift = round(.017*rate)
    reports = []
    for move in (0, shift):
        x, g, ref = fixture(meter, rate, move, part=part)
        source = x.copy()
        result = recurring_texture(x, g, ref, rate, beats_per_bar=meter, origin=31)
        reports.append(result)
        assert np.array_equal(source, x)
        assert result["slots"] == result["inspected"] == meter*4
        assert result["advisory_only"] and not result["unassigned"]
        row, = result["cells"]
        assert row["guide"] == g[part]+31
        assert row["slot"] == part
        assert np.ptp(row["corroborating_frames"])*1_000_000 <= rate*250
        assert len({q["component"] for q in row["checks"]}) >= 2
        template = result["templates"][row["model"]]
        assert len(template["references"]) >= 8
        assert all(t+rate*.15 < g[0]+31 or t-rate*.15 > g[-1]+31
                   for t in template["references"])
        assert json.dumps(result, allow_nan=False)
    assert reports[0]["templates"] == reports[1]["templates"]
    assert reports[1]["cells"][0]["frame"]-reports[0]["cells"][0]["frame"] == shift


def test_absent_and_muted_centre_stay_empty():
    x, g, ref = fixture(variant="empty")
    assert recurring_texture(x, g, ref, 48000, beats_per_bar=4)["cells"] == []
    x, g, ref = fixture()
    row, = recurring_texture(x, g, ref, 48000, beats_per_bar=4)["cells"]
    for width in (24, 192):
        x[row["frame"]-width+1:row["frame"]+width] = 0.
        assert recurring_texture(x, g, ref, 48000, beats_per_bar=4)["cells"] == []
    report = recurring_texture(x, g, ref, 48000, beats_per_bar=4, exclude=[(0, len(x))])
    assert not report["cells"] and not report["templates"] and not report["reference_bars"]


def test_disjoint_references_and_argument_validation():
    x, g, ref = fixture()
    q = recurring_texture(x, g, ref, 48000, beats_per_bar=4,
                          exclude=[(int(ref[8]), int(ref[35]))])
    assert all(not ref[8] <= t <= ref[35] for m in q["templates"] for t in m["references"])
    for options in (dict(component="x"), dict(step=False), dict(step=0), dict(origin=-1),
                    dict(beats_per_bar=4.0), dict(exclude=True), dict(exclude=[(-1, 0)])):
        with pytest.raises(ValueError):
            recurring_texture(x, g, ref, 48000, **dict({"beats_per_bar": 4}, **options))
    for positions in (ref[::-1], ref/48000, ref*0, np.array([]), [ref[-1]+len(x)]):
        with pytest.raises(ValueError):
            recurring_texture(x, g, positions, 48000, beats_per_bar=4)


@pytest.mark.parametrize("rate,meter,part", [(16000, 3, 0), (44100, 4, 1),
                                             (48000, 4, 2), (96000, 3, 3)])
def test_direction_probes_rediscover_each_motion_and_reject_cuts(rate, meter, part):
    x, g, ref = fixture(meter, rate, change=round(rate*.007), part=part)
    initial = x.copy()
    result = recurring_texture(x, g, ref, rate, beats_per_bar=meter, origin=617, verify=True)
    assert result["verified_only"] and not result["withheld"]
    item, = result["cells"]
    assert item["slot"] == part
    evidence = item["validation"]
    assert evidence["status"] == "verified"
    assert evidence["tested"] == evidence["passed"] == len(evidence["probes"]) >= 35
    assert {q["trial"] for q in evidence["probes"]} == {
        "move", "silence", "reverse", "mute", "mirror", "replace", "exchange", "move_core"}
    assert all(q["actual"] == (q["samples"] if q["trial"] == "move" else None)
               for q in evidence["probes"])
    assert item["corroborating_frames"] == evidence["bounds"]
    assert item["guide"] == g[part]+617
    assert np.array_equal(initial, x)
    json.dumps(result, allow_nan=False)


def test_verification_rejects_bad_options_and_does_not_invent_silence():
    x, g, ref = fixture(variant="empty")
    assert not recurring_texture(x, g, ref, 48000, beats_per_bar=4, verify=True)["cells"]
    with pytest.raises(ValueError):
        recurring_texture(x, g, ref, 48000, beats_per_bar=4, verify=1)


@pytest.mark.parametrize("case", ["edge", "unstable", "span", "ambiguous_slot", "verified"])
def test_verify_rejects_bad_witnesses_and_never_wraps(monkeypatch, case):
    from superdj import pulse_texture_probes as checks
    rate = 48000
    t = np.array([30000, 36000, 42000])
    wave = np.zeros((60000, 2), dtype="f4")
    centre = {"edge": 500, "ambiguous_slot": 38999}.get(case, 36000)
    row = dict(model=0, frame=centre+113, slot=1, guide=36113,
               corroborating_frames=[centre+113]*2)
    responses = iter(checks._trials(rate))

    def repeated(data, centres, sample_rate, models):
        assert case != "edge"
        result = {}
        for j in range(len(centres)):
            mode, delta = next(responses)
            if mode != "move" and not (case == "unstable" and mode == "replace"):
                continue
            # Every individual estimate fits within 250 us. Their full
            # interval after undoing the motions can still be wider.
            lo = -7 if delta < 0 and case == "span" else 0
            hi = 7 if delta > 0 and case == "span" else 1
            result[j] = [dict(offset=delta, bounds=[delta+lo, delta+hi])]
        return result

    monkeypatch.setattr(checks, "find_repeats", repeated)
    checks.verify_texture(wave, t, rate, [(None, None)], [row], 113)
    record = row["validation"]
    assert record["status"] == case
    assert row["corroborating_frames"] == [centre+113, centre+113+int(case == "verified")]
    if case == "edge":
        assert record["tested"] == 0
    else:
        assert list(responses) == []
        if case == "unstable":
            assert record["passed"] == record["tested"]-2


def test_independent_late_measurement_catches_shifted_centre():
    from superdj.pulse_texture_direction import _outer_decay
    from superdj.pulse_texture import _patch, _VIEWS, _whiten
    rate = 48000
    rng = np.random.default_rng(128)
    x = rng.normal(0., .1, size=(10000, 2))
    t = 5000
    views = {}
    for key in _VIEWS:
        patch = _patch(x, [t], 2304, key)
        views[key] = (patch, _whiten(patch, rate))
    for delta in (-179, 179, 0):
        y = x.copy()
        y[t-191:t+192] = x[t-191-delta:t+192-delta]
        observations, = _outer_decay(y, [t+delta], views, 0, rate)
        assert [s["lag"] for s in observations] == [-delta]*len(_VIEWS)
