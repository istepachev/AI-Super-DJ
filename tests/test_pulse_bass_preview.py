import json

import numpy as np
import pytest

from superdj.pulse_bass_preview import bass_preview, bass_profile


def _tone(rate=16000, n=64):
    ticks = np.arange(n+1)*round(rate*.5)
    y = .2*np.sin(np.arange(ticks[-1])*(2*np.pi*90/rate))
    return np.column_stack((y, -y)), ticks


def test_before_handoff_only_b_has_bass_and_the_profile_preserves_stereo():
    x, q = _tone()
    y = x.copy()
    # Six complete quarter intervals without bass in A while B is held out.
    y[q[18]:q[24]] = 0.
    a = bass_profile(y, 16000, q)
    b = bass_profile(x, 16000, q)
    assert b[2][-1] > 100.
    report = bass_preview(a, b, 16000, q+999)
    assert report["check"] and report["advisory_only"] and not report["phase_known"]
    assert report["spans"] == report["optimistic_spans"] == [[9., 12.]]
    assert report["start_frame"] == 999
    assert "passed" not in report
    json.dumps(report, allow_nan=False)
    assert not bass_preview(a, b, 16000, q, handoff=[2, 14])["check"]
    assert not bass_preview(a, a, 16000, q)["check"]
    assert not bass_preview(b, a, 16000, q)["check"]
    # A quiet B no longer masks the early gap. Instead B is too quiet
    # after handoff while the outgoing bass is available on A.
    late = bass_preview(a, b, 16000, q, level_db=[0., -48.])
    assert late["check"] and late["spans"] == [[20., 29.]]


def test_local_source_time_is_transferred_via_actual_target_quarters():
    x, q = _tone()
    weak = x.copy()
    weak[q[18]:q[24]] = 0.
    a, b = [bass_profile(y, 16000, q) for y in (weak, x)]
    fast = bass_preview(a, b, 16000, q//2)
    assert fast["longest_seconds"] <= 1.5 and not fast["check"]
    stretch = q.copy()
    stretch[1:19] += np.arange(1, 19)*1600
    stretch[19:] += 18*1600
    moved = bass_preview(a, b, 16000, stretch)
    assert moved["check"] and 10.5 <= moved["spans"][0][0] <= 11.5


def test_unavailable_bass_and_partial_bin_are_not_holes():
    x, q = _tone()
    missing = bass_profile(np.zeros_like(x), 16000, q)
    result = bass_preview(missing, missing, 16000, q)
    assert not result["check"] and not result["spans"]
    short = bass_profile(x[:4000], 16000, [0, 4000])
    result = bass_preview(short, short, 16000, [0, 4000])
    assert result["status"] == "too_short" and not result["check"]


@pytest.mark.parametrize("extra", [
    {"level_db": [1.]}, {"level_db": [1., np.nan]}, {"level_db": ["3", "2"]},
    {"handoff": [4, 3]}, {"handoff": [2, 70]}, {"handoff": 3},
    {"handoff": [False, True]}, {"style": "silent"},
])
def test_bad_routing_has_no_prediction(extra):
    x, q = _tone()
    t = bass_profile(x, 16000, q)
    with pytest.raises(ValueError):
        bass_preview(t, t, 16000, q, **extra)


def test_refuse_mismatched_clocks_and_invalid_audio():
    x, q = _tone()
    t = bass_profile(x, 16000, q)
    for clock in (q+1., q[::-1], q*5, q.astype(bool), [0, 1], q+[1]*len(q)):
        with pytest.raises(ValueError):
            bass_profile(x, 16000, clock)
    with pytest.raises(ValueError):
        bass_preview(t, t, 16000, q[:-1])
    with pytest.raises(ValueError):
        bass_preview(t, t, 44100, q*2)
    with pytest.raises(ValueError):
        bass_preview(t, (16000, q, t[2][::-1]), 16000, q)
    x[-1, -1] = np.inf
    with pytest.raises(ValueError):
        bass_profile(x, 16000, q)


def test_forecast_does_not_replace_the_final_energy_gate():
    from superdj.mixing import envelopes
    from superdj.transition_quality import audit_energy

    x, q = _tone()
    y = x.copy()
    y[q[18]:q[24]] = 0.
    a, b = [bass_profile(t, 16000, q) for t in (y, x)]
    for window in (None, [2, 14]):
        params = dict(handoff_windows={"bass": window}) if window else {}
        route, _ = envelopes(len(x), len(q)-1, **params)
        mixed = route["bass_out"]*y+route["bass_in"]*x
        measured = audit_energy(y, x, mixed, 16000)
        projected = bass_preview(a, b, 16000, q, handoff=window)
        assert projected["longest_seconds"] == measured["sustained_bass_hole_seconds"]
        assert projected["check"] != measured["passed"]
    # Deliberate cancellation is invisible to a power projection.
    assert not bass_preview(b, b, 16000, q)["check"]
    assert not audit_energy(x, -x, x-x, 16000)["passed"]


@pytest.mark.parametrize("meter", [3, 4])
@pytest.mark.parametrize("style", ["default", "zhilin"])
def test_try_handoffs_keeps_width_and_checks_adjacent_levels(meter, style):
    x, q = _tone(n=72)
    weak = x.copy()
    weak[q[20]:q[26]] = 0.
    a, b = [bass_profile(y, 16000, q) for y in (weak, x)]
    ref = bass_preview(a, b, 16000, q, style=style)
    out = bass_preview(a, b, 16000, q, compare_meter=meter, style=style)
    trials = out.pop("comparison")
    assert out == ref and out["check"] and trials["status"] == "consistent"
    item = trials["suggestion"]
    assert item and -8 <= item["shift_bars"] < 0
    base = np.asarray(out["bass_handoff_fraction"])*72
    assert np.allclose(item["handoff"], base+meter*item["shift_bars"])
    assert [t["incoming_change_db"] for t in item["trials"]] == [0, -3, 3]
    for trial in item["trials"]:
        rep = bass_preview(a, b, 16000, q, style=style, handoff=item["handoff"],
                           level_db=[0., trial["incoming_change_db"]])
        assert not trial["check"] and not rep["check"] and rep["spans"] == trial["spans"]
    assert "passed" not in trials
    json.dumps(trials, allow_nan=False)


def test_dont_move_a_clear_or_unshiftable_transfer():
    x, q = _tone()
    b = bass_profile(x, 16000, q)
    out = bass_preview(b, b, 16000, q, compare_meter=4)["comparison"]
    assert out["status"] == "clear" and out["suggestion"] is None and not out["evaluated"]
    weak = bass_profile(x*0., 16000, q)
    result = bass_preview(b, weak, 16000, q, compare_meter=4, handoff=[0., 64.])
    assert result["check"] and result["comparison"]["suggestion"] is None
    assert result["comparison"]["evaluated"] == 0
    for meter in (False, 1, 3.0, "4"):
        with pytest.raises(ValueError):
            bass_preview(b, b, 16000, q, compare_meter=meter)
