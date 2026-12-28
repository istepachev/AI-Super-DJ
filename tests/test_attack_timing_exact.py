"""Regression tests for exact source/output sample coordinates.

All audio fixtures in this module are in memory. No full render is run.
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


@pytest.mark.parametrize('half_frame', [4800.5, 4801.5])
def test_nonzero_half_sample_origin_preserves_every_shared_clock_control(half_frame):
    from superdj.render import _Window, _warp_anchors

    rate = 48000
    clock = sync.shared_clock(118, 118, 32, rate)
    start = half_frame / rate * (clock['end_bpm'] / 118)
    beats = start + np.arange(33) * 60 / 118
    window = _Window(beats, 8, 4, 118, clock['frames'], clock=clock)
    warp = _warp_anchors({'bpm': 118, 'downbeats': beats[::4]}, trim_start=0., trim_end=20.,
                         source_frames=20 * rate, sample_rate=rate, head=window, tail=None,
                         max_tempo_change=.08, max_local_warp_change=.15)
    mapped = [round(row['output_seconds'] * rate) for row in warp['input_output_beat_mapping']['head']]
    origin = round(half_frame)
    assert mapped == [origin + frame for frame in clock['beat_output_frames']]
    anchors = [row['output_frame'] for row in warp['anchors'] if row['role'] == 'head_sync_control']
    assert [origin, *anchors] == [origin + frame for frame in clock['output_frames']]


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
    actual_row = kick_grid.template_attack_rows(audio, sr, [centre], template)[0]
    exact = template_attack_rows_exact(audio, sr, [centre], template)[0]
    assert actual_row["eligible"] and exact["eligible"]
    assert actual_row["template_correlation"] == exact["template_correlation"]
    assert actual_row["alternative_peak_margin"] == exact["alternative_peak_margin"]
    assert exact["time"] == actual/sr
    assert actual_row["time"] == exact["time"]


def test_native_bass_match_reports_detector_sample_with_fractional_search_centre():
    from superdj.native_onset_estimate_witness import _rows_on_band, _templates

    rate = 8000
    observed_frame = rate + 72
    signal = np.zeros(3 * rate, dtype='float32')
    pulse = np.random.default_rng(42).normal(size=456)
    signal[observed_frame - 96:observed_frame + 360] = pulse
    templates = _templates(signal, [observed_frame / rate])
    actual = _rows_on_band(signal, [1.000061], templates)[0]
    assert actual['eligible']
    assert actual['time'] == observed_frame / rate


@pytest.mark.parametrize(('shift', 'coarse_frames'), [(1, 0), (145, 144)])
def test_native_front_refines_only_the_confirmed_attack_at_actual_pcm_rate(shift, coarse_frames):
    from scipy.signal import sosfilt
    from superdj.native_onset_grid import (causal_reference_band, match_reference_templates,
                                         reference_templates)
    from superdj.native_sample_timing import localize_sample_fronts, retain_sample_fronts

    rate = 48000
    rng = np.random.default_rng(42)
    burst = sosfilt(butter(3, (140, 1300), btype='bandpass', fs=rate, output='sos'), rng.normal(size=4000))
    burst *= np.exp(-np.arange(len(burst)) / (.016 * rate))
    source = np.zeros((2 * rate, 2), dtype='float32')
    source[rate:rate+len(burst)] = burst[:, None]
    delayed = np.zeros_like(source)
    delayed[shift:] = source[:-shift]
    coarse_templates, _ = reference_templates(causal_reference_band(source, rate), [1.], 'initial')
    coarse = match_reference_templates(delayed, rate, [1.], coarse_templates)
    assert coarse[0]['eligible']
    assert round(coarse[0]['time'] * rate) - rate == coarse_frames
    templates, frames, offsets = retain_sample_fronts(source, rate, [1.], [0])
    assert frames[0] is not None
    measured = localize_sample_fronts(delayed, rate, coarse, templates, frames, offsets)[0]
    assert measured['observed_pcm_frame'] - measured['prepared_pcm_front_frame'] == shift
    assert localize_sample_fronts(delayed, rate, [{**coarse[0], 'eligible': False}], templates, frames, offsets) == [None]


def test_native_front_audit_rebases_cropped_pcm_and_detects_one_real_sample(monkeypatch):
    from scipy.signal import sosfilt
    from superdj.native_onset_grid import causal_reference_band, reference_templates
    from superdj.native_sample_timing import retain_sample_fronts

    rate = 48000
    target = rate
    source = np.zeros((2 * rate, 2), dtype='float32')
    noise = np.random.default_rng(42).normal(size=4000)
    burst = sosfilt(butter(3, (140, 1300), btype='bandpass', fs=rate, output='sos'), noise)
    source[target:target+len(burst)] = (burst * np.exp(-np.arange(len(burst)) / (.016 * rate)))[:, None]
    native, prepared_frames, offsets = retain_sample_fronts(source, rate, [1.], [0])
    raw_front = prepared_frames[0]
    assert raw_front is not None
    # Rebuild the prepared identity around the raw physical onset, as the
    # renderer does with a retained source event. Move that front one sample.
    centre = raw_front / rate
    signal = causal_reference_band(source, rate)
    full, _ = reference_templates(signal, [centre], 'full')
    short, _ = reference_templates(signal, [centre], 'initial')
    native, prepared_frames, offsets = retain_sample_fronts(source, rate, [centre], [0])
    assert prepared_frames == [raw_front]
    archives = {}
    for path, bank in [('full', full), ('short', short), ('native', native)]:
        buffer = BytesIO()
        np.savez(buffer, templates=bank)
        archives[path] = buffer.getvalue()
    original_load = np.load
    monkeypatch.setattr(kick_grid.np, 'load', lambda path, **options: original_load(BytesIO(archives[path]), **options))
    delayed = np.zeros_like(source)
    delayed[1:] = source[:-1]
    output = BytesIO()
    sf.write(output, delayed, rate, subtype='FLOAT', format='WAV')
    output.seek(0)
    visibility = {'canonical_primary_visible_beats':[1], 'canonical_initial_front_visible_beats':[1],
                  'initial_front_visible_beats':[1]}
    reference = {'events':[{'beat':1,'output_seconds':centre}], 'native_mixture_reference':visibility,
                 'canonical_front_attack_templates_path':'full', 'canonical_initial_front_attack_templates_path':'short',
                 'pcm_front_attack_templates_path':'native', 'prepared_pcm_front_frames':prepared_frames,
                 'prepared_pcm_front_offsets':offsets}
    warp = {'input_output_beat_mapping':{'head':[{'beat':beat,'output_seconds':t}
                                                for beat,t in enumerate((centre-.5,centre,centre+.5))],'tail':[]},
            'source_kick_alignment':{'head':reference}}
    audit = kick_grid.rendered_attack_audit(output, warp, rate)
    observed = next(point for point in audit['measured'] if point['view'] == 'pcm_initial_front')
    assert (observed['expected_output_frame'], observed['observed_output_frame']) == (raw_front, raw_front+1)
    assert observed['delay_seconds'] == 1/rate


def test_late_body_landmark_uses_the_energy_contour_not_the_bass_carrier_phase():
    from superdj.native_body_timing import match_body, retain_original_bodies, retain_prepared_bodies

    rate = 8000
    body = 8608
    t = (np.arange(2 * rate) - body) / rate
    envelope = np.exp(-.5 * (t/.014)**2) + .36 * np.exp(-.5 * ((t-.052)/.009)**2)
    source = envelope * np.cos(2*np.pi*90*t)
    phase_shifted = envelope * np.sin(2*np.pi*90*t)
    originals = retain_original_bodies(source, [
        {'beat_index':8, 'low_body_sample':body, 'raw_front_sample':8000, 'low_eligible':True},
        {'beat_index':9, 'low_body_sample':body, 'raw_front_sample':8400, 'low_eligible':True},
    ], rate)
    assert set(originals) == {8}
    warp = {'trim_start_seconds':0., 'anchors':[
        {'source_frame':0,'output_frame':0}, {'source_frame':16000,'output_frame':14400}]}
    events = [{'beat':1,'absolute_source_beat_index':8,'prepared_clip_native_sample':8000,'output_seconds':.9}]
    observations, references = retain_prepared_bodies(source,warp,events,originals,rate,rate)
    assert observations[0]['expected_body_frame'] == 7200 + round(608 * .9)
    delayed = np.r_[np.zeros(55), phase_shifted[:-55]]
    result = match_body(delayed, body/rate, references[0])
    assert result['eligible']
    assert round(result['time'] * rate) == body + 55
    continuous_bass = np.cos(2*np.pi*90*t)
    assert not match_body(continuous_bass, body/rate, references[0])['eligible']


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


def test_exact_attack_lock_preserves_waveform_and_moves_only_local_timing():
    from superdj.sample_locked_deck import lock_attack_samples

    rate = 48000
    audio = np.zeros((2 * rate, 2), dtype='float32')
    offsets = [(23793, 24000), (48061, 48000), (72000, 72000)]
    pulse = np.random.default_rng(42).normal(0, .1, (240, 2)).astype('float32')
    for observed, _ in offsets:
        audio[observed:observed + len(pulse)] = pulse
    out, joins = lock_attack_samples(audio, rate, offsets)
    assert len(out) == len(audio)
    assert np.array_equal(audio[:6000], out[:6000])
    assert np.array_equal(audio[-6000:], out[-6000:])
    for _, target in offsets:
        assert np.array_equal(out[target:target + len(pulse)], pulse)
    assert len(joins) == 3
    assert np.isfinite(out).all()


def test_two_attacks_in_one_beat_keep_independent_source_timing():
    from superdj.sample_locked_deck import locate_preserved_attack, lock_attack_samples

    rate = 48000
    audio = np.zeros((rate, 2), dtype='float32')
    anchors = [(23043, 22873), (23743, 23560), (24009, 24000)]
    rng = np.random.default_rng(42)
    for observed, _ in anchors:
        audio[observed - 24:observed + 72] = rng.normal(0, .1, (96, 2))

    # The source contains an additional click closer than the join limit.
    with pytest.raises(ValueError, match='Distinct, ordered attack fronts'):
        lock_attack_samples(audio, rate, anchors)

    chosen = [anchors[0], anchors[1], (24362, 24352)]
    audio[24338:24434] = rng.normal(0, .1, (96, 2))
    corrected, _ = lock_attack_samples(audio, rate, chosen)
    for observed, target in chosen:
        reference = audio[observed - 72:observed + 72]
        assert locate_preserved_attack(corrected, reference, target, 98) == target
    assert len(corrected) == len(audio)


def test_align_early_upper_attack_without_delaying_grid_kick():
    from superdj.sample_locked_deck import align_upper_attack

    rate = 48000
    target, pickup, secondary = 24000, 22725, 22000
    frames = np.arange(rate)
    wave = .18 * np.sin(2 * np.pi * 63 * (frames - target) / rate)
    wave *= np.exp(-((frames - target - 1040) / 1400) ** 2)
    audio = np.column_stack((wave, -.8 * wave)).astype('float32')
    burst = .09 * np.exp(-np.arange(100) / 32) * np.sin(2 * np.pi * 2100 * np.arange(100) / rate)
    for frame in (pickup, secondary):
        audio[frame:frame + 100] += burst[:, None]
    before = audio.copy()

    proof = align_upper_attack(audio, rate, pickup, target)
    assert proof['kick_shift_frames'] == 0
    assert proof['source_reduction_db'] < -20
    assert np.array_equal(audio[secondary - 24:secondary + 124], before[secondary - 24:secondary + 124])
    assert np.argmax(np.abs((audio - before)[target:target + 100, 0])) == np.argmax(np.abs(burst))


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
    real = sync.transient_drift(source, output, warp, sr)["measured"][0]
    source.seek(0); output.seek(0)
    new = isolated_drift_exact(source, output, warp, sr)["measured"][0]
    assert abs(real["delay_seconds"]) < 2/sr
    assert abs(new["delay_seconds"]) < 2/sr
    assert abs(new["secant_vs_exact_map_error_seconds"]-.0045) < 2/sr
    # The shared grid target remains .6 seconds, so this native offbeat is
    # NOT made into a credible quarter-note coincidence by the math fix.
    assert real["grid_output_seconds"] == new["grid_output_seconds"] == .6


@pytest.mark.parametrize(('source_frames', 'output_frames'), [(13_000_000, 12_000_000), (12_000_000, 13_000_000)])
def test_production_projects_acceleration_and_deceleration_with_exact_ratio(source_frames, output_frames):
    frame = 11_845_679
    assert sync.project_source_frame(frame, [0, source_frames], [0, output_frames]) == Fraction(frame * output_frames, source_frames)


def test_compensated_control_does_not_move_isolated_audit_target():
    warp = _warp()
    anchor = warp['anchors'][3]
    anchor['intended_output_frame'] = anchor['output_frame']
    anchor['output_frame'] -= 240
    source = _impulse_stream(30240, 48000)
    output = _impulse_stream(30216, 48000)
    audit = sync.transient_drift(source, output, warp, 48000)
    assert audit['measured'][0]['delay_seconds'] == pytest.approx(-.005)


def test_isolated_preview_keeps_exact_full_deck_source_projection():
    warp = _warp()
    warp['timing_audit_pcm_start_frame'] = 12000
    for point in warp['input_output_beat_mapping']['head']:
        point['output_seconds'] -= .25
    source = _impulse_stream(30240, 48000)
    output = _impulse_stream(30456 - 12000, 48000)
    measured = sync.transient_drift(source, output, warp, 48000)['measured'][0]
    assert measured['observed_output_frame'] == 30456
    assert measured['delay_seconds'] == 0.


def test_confirmed_compensation_keeps_unknown_and_conflicting_beat_controls_fixed():
    rate = 48000
    warp = {
        'anchors': [dict(source_frame=6000 * i, output_frame=6000 * i,
                         role='head_sync_control') for i in range(21)],
        'input_output_beat_mapping': {'head': [{'output_seconds': .5 * i} for i in range(6)], 'tail': []},
        'source_kick_alignment': {'head': {'canonical_front_attack_templates_path': 'confirmed'}},
    }
    canonical = 'canonical_causal_full_native_event'
    rows = [dict(role='head', grid_output_seconds=t, view=view, measurement_identity=identity,
                 delay_seconds=delay) for t, view, identity, delay in (
                     (.5, 'primary', canonical, .006),
                     (1.5, 'primary', canonical, .006),
                     (2., 'primary', canonical, .00675),
                     (2., 'bass_body', None, -.007),
                 )]
    sync.compensate_backend_drift(warp, {'measured': rows}, rate)
    assert [a['output_frame'] for a in warp['anchors'][::4]] == [0, 23712, 48000, 71712, 96000, 120000]
    assert rows[-1]['delay_seconds'] == -.007


def _front_row(frame, error, *, view='pcm_initial_front'):
    return {'role':'head','beat':frame//24000,'view':view,'grid_output_seconds':frame/48000,
            'expected_output_frame':frame,'observed_output_frame':frame+error,'delay_seconds':error/48000,
            'measurement_identity':'canonical_causal_24ms_native_front' if view == 'initial_front' else None}


@pytest.mark.parametrize(('residual', 'coarse', 'refine_samples'), [(1, 0, True), (145, 144, False)])
def test_native_sample_error_drives_the_locally_held_control(residual, coarse, refine_samples):
    warp = {
        'anchors': [dict(source_frame=6000 * i, output_frame=6000 * i,
                         role='head_sync_control') for i in range(17)],
        'input_output_beat_mapping': {'head': [{'output_seconds': .5 * i} for i in range(5)], 'tail': []},
        'source_kick_alignment': {'head': {'canonical_front_attack_templates_path': 'confirmed'}},
    }
    measured = [_front_row(24000, coarse, view='initial_front'), _front_row(24000, residual)]
    sync.compensate_backend_drift(warp, {'measured': measured}, 48000, refine_samples=refine_samples)
    assert [a['output_frame'] for a in warp['anchors'][::4]] == [0, 24000-residual, 48000, 72000, 96000]


def test_sample_refinement_protects_previously_measured_attacks():
    from superdj.attack_candidate import improves_pcm_fronts, native_candidate_state

    before = {'measured': [_front_row(24000, 1), _front_row(48000, 0), _front_row(48000, 0, view='initial_front')]}
    good = {'measured': [_front_row(24000, 0), *before['measured'][1:]]}
    assert improves_pcm_fronts({}, before, good)
    assert not improves_pcm_fronts({}, before, {'measured':good['measured'][:2]})
    assert not improves_pcm_fronts({}, before, {'measured':[_front_row(24000, 0), _front_row(48000, 1), good['measured'][2]]})
    warp = {'source_kick_alignment': {'head': {'events': list(range(8))}}}
    extra = {'measured': [_front_row(24000 * i, 0) for i in range(1,9)]}
    assert not native_candidate_state(warp, extra)['coverage_complete']


@pytest.mark.parametrize(('event_times', 'expected'), [
    ((.5, 1.5), [0, 23760, 48000, 71760, 96000]),
    ((), [0, 24000, 48000, 72000, 96000]),
])
def test_legacy_source_compensation_holds_unobserved_quarter(event_times, expected):
    rate = 48000
    warp = {
        'anchors': [dict(source_frame=6000 * i, output_frame=6000 * i,
                         role='tail_sync_control') for i in range(17)],
        'input_output_beat_mapping': {'head': [], 'tail': [{'output_seconds': .5 * i} for i in range(5)]},
        'source_kick_alignment': {'tail': {'events': [{'output_seconds': t} for t in event_times]}},
    }
    audit = {'measured': [dict(role='tail', grid_output_seconds=t, delay_seconds=.005)
                          for t in (.5, 1., 1.5)]}
    sync.compensate_backend_drift(warp, audit, rate)
    assert [a['output_frame'] for a in warp['anchors'][::4]] == expected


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
