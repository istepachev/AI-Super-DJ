"""Regression tests for exact source/output sample coordinates.

All audio fixtures in this module are in memory. No real build or renderer
is run, and the pinned production implementation is untouched.
"""
from fractions import Fraction
from io import BytesIO

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from superdj import kick_grid, sync
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"/"transition_pipeline_v2"))
from attack_timing_exact import (
    IntegerFrameMap, decompose_measured_audit, isolated_drift_exact,
    isolated_trial_exact_timing, project_attack_events, project_pair_index, template_attack_rows_exact,
)


def test_integer_frame_map_120_to_130_preserves_exact_ratio_and_rejects_outside():
    # 120 BPM -> 130 BPM has a 12/13 duration ratio, no floating point
    # accumulation even at a distant native source position.
    mapping = IntegerFrameMap((0, 13_000_000), (0, 12_000_000))
    event = 12_345_679
    assert mapping.project(event) == Fraction(event*12, 13)
    assert abs(mapping.nearest_output_frame(event)-mapping.project(event)) <= Fraction(1, 2)
    assert mapping.project_index((0, 13, event, 13_000_000)) == (
        Fraction(0), Fraction(12), Fraction(event*12, 13), Fraction(12_000_000))
    with pytest.raises(ValueError, match="outside"):
        mapping.project(-1)
    with pytest.raises(ValueError, match="increasing"):
        IntegerFrameMap((0, 13, 13), (0, 12, 24))
    with pytest.raises(TypeError, match="integer"):
        mapping.project(12.5)


def test_exact_interval_does_not_fabricate_a_backend_bound():
    mapping = IntegerFrameMap((0, 100, 200), (0, 92, 200))
    report = mapping.output_interval(97, 104)
    assert report["nominal_output_frames"] == (89, 97)
    assert report["possible_pcm_output_frames"] is None
    assert report["hard_veto_supported"] is False
    report = mapping.output_interval(97, 104, certified_backend_bound_frames=8)
    assert report["possible_pcm_output_frames"] == (81, 105)
    assert report["hard_veto_supported"] is True


def test_project_pair_index_places_different_decks_on_one_global_frame_clock():
    a = IntegerFrameMap((0, 1000), (0, 1250))
    b = IntegerFrameMap((0, 1300), (0, 1200))
    result = project_pair_index(a,b,{1:400,2:800},{1:0,3:650},48000,
                                outgoing_deck_start_frame=10000,
                                incoming_deck_start_frame=10500)
    assert result['comparable_native_beats']==1
    assert result['events'][0]['exact_delta_frames_numerator']==0
    assert result['maximum_nominal_pair_difference_seconds']==0
    assert result['unpaired_outgoing_beats']==[2]
    assert result['unpaired_incoming_beats']==[3]
    assert not result['hard_veto']


def test_template_row_reports_the_pcm_frame_not_search_centre_fraction():
    sr = 8000
    audio = np.zeros((sr*3, 2), dtype="float32")
    t = np.arange(456)/sr
    pulse = .2*np.random.default_rng(29).normal(size=len(t))*np.exp(-np.maximum(t-.012, 0)/.008)
    pulse[:96] = 0
    actual = sr+72
    audio[actual-96:actual+360] = pulse[:, None]
    band = sosfiltfilt(butter(3, (100, 1400), btype="bandpass", fs=sr, output="sos"), audio[:, 0])
    template = band[actual-96:actual+96].copy()[None, :]
    # Arbitrary fractional search centre, measured signal and correlation
    # genuinely on a different integer position in the detector's PCM.
    centre = 1.000061
    old = kick_grid.template_attack_rows(audio, sr, [centre], template)[0]
    exact = template_attack_rows_exact(audio, sr, [centre], template)[0]
    assert old["eligible"] and exact["eligible"]
    assert old["template_correlation"] == exact["template_correlation"]
    assert old["alternative_peak_margin"] == exact["alternative_peak_margin"]
    assert exact["time"] == actual/sr
    assert old["time"]-exact["time"] == pytest.approx(61e-6)


def _warp():
    return {
        "anchors": [dict(source_frame=0, output_frame=0),
                    dict(source_frame=4800, output_frame=4800),
                    dict(source_frame=28800, output_frame=28800),
                    dict(source_frame=30240, output_frame=30456),
                    dict(source_frame=52800, output_frame=52800),
                    dict(source_frame=57600, output_frame=57600)],
        "trim_start_seconds": 0.,
        "input_output_beat_mapping": {
            "head": [dict(source_seconds=.1, output_seconds=.1),
                     dict(source_seconds=.6, output_seconds=.6),
                     dict(source_seconds=1.1, output_seconds=1.1)], "tail": []},
        "source_kick_alignment": {"head": {"events": [dict(beat=1, source_seconds=.63,
                                                            output_seconds=.6)]}},
    }


def test_map_backend_and_grid_can_be_different_without_changing_a_timing_gate():
    warp = _warp(); sr = 48000
    # Model an intentional precompensation and a verified whole-clip shift.
    anchor = warp["anchors"][3]
    anchor["intended_output_frame"] = anchor["output_frame"]
    anchor["output_frame"] -= 144
    warp["constant_output_phase"] = dict(applied=True, advance_frames=48)
    projection = project_attack_events(warp, sr)
    event = projection["events"][0]
    assert not projection["hard_veto"]
    assert event["source_frame"] == 30240
    assert event["nominal_map_output_seconds"] == .6345
    assert event["map_output_seconds"] == .6315
    measured = dict(measured=[dict(role="head", beat=1, view="primary",
                                  observed_seconds=.602, grid_output_seconds=.6)])
    result = decompose_measured_audit(warp, sr, measured)
    row = result["events"][0]
    assert row["current_map_with_constant_shift_seconds"] == pytest.approx(.6305)
    assert row["grid_to_map_seconds"] == pytest.approx(.0305)
    assert row["map_to_pcm_match_seconds"] == pytest.approx(-.0285)
    assert row["grid_to_pcm_total_seconds"] == pytest.approx(.002)
    assert abs(row["closure_error_seconds"]) < 1e-15


def _impulse_stream(center, sr):
    x = np.zeros((57600, 2), dtype="float32")
    # A unique narrow asymmetric pulse avoids a broad plateau in the envelope.
    offset = np.arange(-90, 90)
    x[center+offset] = np.exp(-(offset/9.)**2)[:, None]
    f = BytesIO(); sf.write(f, x, sr, subtype="FLOAT", format="WAV"); f.seek(0)
    return f


def test_isolated_fallback_uses_containing_segment_not_adjacent_beat_secant():
    warp = _warp(); sr = 48000
    source = _impulse_stream(30240, sr)
    output = _impulse_stream(30456, sr)
    old = sync.transient_drift(source, output, warp, sr)["measured"][0]
    source.seek(0); output.seek(0)
    new = isolated_drift_exact(source, output, warp, sr)["measured"][0]
    assert abs(old["delay_seconds"]-.0045) < 2/sr
    assert abs(new["delay_seconds"]) < 2/sr
    assert abs(new["secant_vs_exact_map_error_seconds"]-.0045) < 2/sr
    # The shared grid target remains .6 seconds, so this native offbeat is
    # NOT made into a credible quarter-note coincidence by the math fix.
    assert old["grid_output_seconds"] == new["grid_output_seconds"] == .6


def test_opt_in_context_leaves_original_module_functions_untouched_after_use():
    old_template, old_audit, old_drift = (
        kick_grid.template_attack_rows, kick_grid.rendered_attack_audit, sync.transient_drift)
    with isolated_trial_exact_timing(exact_isolated_fallback=True):
        assert kick_grid.template_attack_rows is template_attack_rows_exact
        assert sync.transient_drift is isolated_drift_exact
        assert kick_grid.rendered_attack_audit is not old_audit
        with pytest.raises(RuntimeError, match="already active"):
            with isolated_trial_exact_timing():
                pass
    assert kick_grid.template_attack_rows is old_template
    assert kick_grid.rendered_attack_audit is old_audit
    assert sync.transient_drift is old_drift
