"""Exercise the same prepared-file callbacks the renderer uses, with both origins."""
from copy import deepcopy
import json
from fractions import Fraction

import numpy as np
import pytest
import soundfile as sf

from superdj import onset_dry as dry
from superdj import onset_programme as prog
from superdj.pulse_transfer import observe_deck, pair_forecast


def run(root, role, origin, offsets, *, rate=48000, enabled=True, weak=(), phases=None):
    rng = np.random.default_rng(origin+23)
    n = len(offsets)
    step = round(rate*.14)
    grid = [origin+j*step for j in range(n)]
    src = np.zeros((origin+(n+1)*step, 2), dtype="float32")
    deck = np.zeros_like(src)
    cells = []
    actual = []
    for i, t in enumerate(grid):
        phase = Fraction(*phases[i]) if phases else Fraction((0, -50, 60, 33)[i % 4])
        burst = rng.normal(0., .09, (round(rate*.022), 2)).astype("float32")
        native = round(t+phase)
        dest = native+offsets[i]
        assert min(native, dest) >= 0
        src[native:native+len(burst)] = burst
        deck[dest:dest+len(burst)] = burst
        cells.append([t, native, "digital_start", i not in weak, float(phase/rate*1.e6)])
        actual.append([phase.numerator, phase.denominator] if i not in weak else None)
    a, b = [root/(role+"-"+part+".wav") for part in ("src", "deck")]
    sf.write(a, src, rate, subtype="FLOAT")
    sf.write(b, deck, rate, subtype="FLOAT")
    before = [p.read_bytes() for p in (a, b)]
    section = dict(clock="shared_phase", target_frames=grid, cells=cells, exact_phase=actual)
    if enabled:
        section["advisory"] = dict(audition=dict(chunks=[], exact_phase=[None]*n))
    report = dict(rate=rate, divisions=4, roles={role: section})
    received = observe_deck(a, b, report, rate)
    assert before == [p.read_bytes() for p in (a, b)]
    readings = dict(source_subdivisions=report, rendered_subdivisions=received)
    return json.loads(json.dumps(readings, allow_nan=False)), src, deck


@pytest.mark.parametrize("rate", [32000, 44100, 48000, 96000])
@pytest.mark.parametrize("origin", [0, 13001])
def test_bounded_crops_preserve_every_signed_probe(tmp_path, rate, origin):
    shifts = [0, -9, 17, -40, 35, -20, 2, -13]
    v, x, y = run(tmp_path, "tail", origin, shifts, rate=rate, weak=[6])
    section = v["source_subdivisions"]["roles"]["tail"]
    steps = v["rendered_subdivisions"]["tail"]["audition"]["isolated"]
    rows = prog._rows(section, len(x), len(y))
    assert steps["probes"] == dry.measure(x, y, rows, rate)
    assert steps["probes"][6] is None
    if not origin:
        assert all(obs[1] == "edge" for obs in steps["probes"][0][0])
    for n in (1, 2, 3, 5, 7):
        assert len(steps["probes"][n][0]) == 5
        assert all(shot[2] == [shifts[n], shifts[n]] for shot in steps["probes"][n][0])


def test_pair_reports_opposite_offsets_on_internal_subdivisions(tmp_path):
    a = run(tmp_path, "tail", 15401, [0, -75, -16, -150, 0, 0, 0, 0])[0]
    b = run(tmp_path, "head", 6700, [0, 72, -20, -150, 0, 0, 0, 0], weak=[7])[0]
    assert "dry_readback" not in pair_forecast(a, b, 48000, project_incoming=True)
    rep = pair_forecast(a, b, 48000)["dry_readback"]
    assert rep["origins"] == [15401, 6700]
    assert not rep["cleared"] and not rep["master_checked"] and rep["advisory_only"]
    assert rep["review"]["over_3ms"] == [["a", 3], ["b", 3], ["b_minus_a", 1]]
    assert rep["rows"]["a"][1]["error_samples"] == [[-75, 1]]*2
    assert rep["rows"]["b_minus_a"][1]["error_samples"] == [[147, 1]]*2
    assert rep["rows"]["b_minus_a"][3]["error_samples"] == [[0, 1]]*2
    assert rep["rows"]["b"][7]["status"] == "unconfirmed"
    assert rep["rows"]["a"][2]["vs_grid"] == "within_3ms"
    assert rep["rows"]["a"][2]["verdict"] == "within_3ms"
    assert rep["rows"]["a"][5]["verdict"] == "within_250us"
    assert rep["rows"]["a"][5]["vs_grid"] == "within_3ms"
    json.dumps(rep, allow_nan=False)


def test_tie_break_on_native_clock_survives_odd_transition_start(tmp_path):
    a = run(tmp_path, "tail", 12501, [0]*4, phases=[[1, 2]]*4)[0]
    b = run(tmp_path, "head", 8050, [0]*4, phases=[[1, 2]]*4)[0]
    rep = pair_forecast(a, b, 48000)["dry_readback"]
    assert rep["rows"]["a"][0]["error_samples"] == [[1, 2]]*2
    assert rep["rows"]["b"][0]["error_samples"] == [[-1, 2]]*2
    assert rep["rows"]["b_minus_a"][0]["error_samples"] == [[-1, 1]]*2


def test_pre_existing_confirmed_translation_is_compared_to_declared_intent(tmp_path):
    a = run(tmp_path, "tail", 11000, [0, -14, 0, 0],
            phases=[[0, 1], [14, 1], [1, 1], [0, 1]])[0]
    b = run(tmp_path, "head", 8000, [0]*4)[0]
    v = pair_forecast(a, b, 48000)["dry_readback"]["rows"]["a"][1]
    assert v["error_samples"] == [[-14, 1]]*2
    event = dict(role="tail", slot=1, shift=14, target=11000+6720, method="digital_start")
    a["verified_interior_translations"] = dict(
        events=[event], source_clock_changed=False, unchanged_quarter_observations=True,
        combined_wave_checked=False)
    v = pair_forecast(a, b, 48000)["dry_readback"]["rows"]["a"][1]
    assert v["locked"] and v["phase"] == [14, 1] and v["intended_phase"] == [0, 1]
    assert v["error_samples"] == [[0, 1]]*2
    for changes in (dict(shift=0), dict(slot=0), dict(method="noise"), dict(shift=145),
                    dict(role="missing"), dict(target=7)):
        saved = deepcopy(a)
        saved["verified_interior_translations"]["events"][0].update(changes)
        with pytest.raises(ValueError, match="translation"):
            pair_forecast(saved, b, 48000)


def test_no_request_or_partial_data_is_never_an_approval(tmp_path):
    a = run(tmp_path, "tail", 11000, [0]*4, enabled=False)[0]
    b = run(tmp_path, "head", 8000, [0]*4, enabled=False)[0]
    assert "dry_readback" not in pair_forecast(a, b, 48000)
    c = run(tmp_path, "head", 8000, [0]*4)[0]
    report = pair_forecast(a, c, 48000)["dry_readback"]
    assert not report["cleared"] and report["unavailable"] == ["not_requested", None]
    low = [run(tmp_path, side, 9000, [0]*4, rate=16000)[0] for side in ("tail", "head")]
    report = pair_forecast(*low, 16000)["dry_readback"]
    assert not report["cleared"] and report["unavailable"] == ["unsupported_rate"]*2


def test_receipts_do_not_transfer_to_different_source_positions(tmp_path):
    a = run(tmp_path, "tail", 13001, [0]*4)[0]
    b = run(tmp_path, "head", 8000, [0]*4)[0]
    changed = deepcopy(a)
    changed["rendered_subdivisions"]["tail"]["audition"]["isolated"]["probes"][1] = None
    with pytest.raises(ValueError, match="readings"):
        pair_forecast(changed, b, 48000)
    changed = deepcopy(a)
    changed["source_subdivisions"]["roles"]["tail"]["cells"][1][1] += 1
    with pytest.raises(ValueError, match="clock"):
        pair_forecast(changed, b, 48000)
