"""Opt-in exact timing diagnostics for a separately admitted render trial.

The integer keyframe map describes a mathematical transport, NOT a promise
about the location of an acoustic transient after a pitch-preserving DSP.
No detector threshold or PCM acceptance tolerance is changed here. The
separate adapter leaves the frozen production modules and their hashes intact.
"""
from __future__ import annotations

from bisect import bisect_right
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from functools import wraps
import math

import numpy as np
import soundfile as sf
from scipy.ndimage import uniform_filter1d

from superdj import kick_grid, sync


_TEMPLATE_RATE = 8000
_original_template_rows = kick_grid.template_attack_rows
_original_rendered_audit = kick_grid.rendered_attack_audit
_original_transient_drift = sync.transient_drift


@dataclass(frozen=True)
class IntegerFrameMap:
    """Exact monotone piecewise-linear transport in source/output frames.

    A native recorded sample has an integer coordinate. Its mathematical
    image may be fractional. Keep the rational image until the one deliberate
    sample quantisation; do not round intermediate BPM/seconds calculations.
    """

    source: tuple[int, ...]
    output: tuple[int, ...]

    def __post_init__(self):
        if (len(self.source) != len(self.output) or len(self.source) < 2 or
                any(type(v) is not int for v in (*self.source, *self.output)) or
                any(b <= a for a, b in zip(self.source, self.source[1:])) or
                any(b <= a for a, b in zip(self.output, self.output[1:]))):
            raise ValueError("Expected strictly increasing integer keyframes")

    @classmethod
    def from_warp(cls, warp, *, intended=False):
        anchors = warp["anchors"]
        # A compensated control retains its original desired output keyframe.
        # Never retarget the verifier to a moved backend-compensation control.
        return cls(tuple(a["source_frame"] for a in anchors), tuple(
            a.get("intended_output_frame", a["output_frame"]) if intended
            else a["output_frame"] for a in anchors))

    def project(self, source_frame: int) -> Fraction:
        if type(source_frame) is not int:
            raise TypeError("Native measured coordinate must be an integer sample")
        if not self.source[0] <= source_frame <= self.source[-1]:
            raise ValueError("Source position is outside the admitted map")
        i = min(bisect_right(self.source, source_frame) - 1, len(self.source) - 2)
        xa, xb = self.source[i:i + 2]
        ya, yb = self.output[i:i + 2]
        return Fraction(ya) + Fraction((source_frame - xa) * (yb - ya), xb - xa)

    def nearest_output_frame(self, source_frame: int) -> int:
        return round(self.project(source_frame))

    def project_index(self, source_positions):
        """Map a previously measured source attack index without reading PCM."""
        return tuple(self.project(p) for p in source_positions)

    def output_interval(self, first_source_frame: int, last_source_frame: int,
                        *, certified_backend_bound_frames: int | None = None):
        """Project uncertainty, never label an unknown backend a hard veto.

        The caller must supply a conservative, independently established DSP
        bound for the specific transform/method if it wants a possible real
        output interval. A nominal or statistically estimated radius is not a
        certification and must not be supplied as this argument.
        """
        if first_source_frame > last_source_frame:
            raise ValueError("Reversed source interval")
        first, last = self.project(first_source_frame), self.project(last_source_frame)
        nominal = (math.floor(first), math.ceil(last))
        if certified_backend_bound_frames is None:
            return dict(nominal_output_frames=nominal, possible_pcm_output_frames=None,
                        backend_bound_certified=False, hard_veto_supported=False)
        if type(certified_backend_bound_frames) is not int or certified_backend_bound_frames < 0:
            raise ValueError("Invalid certified backend displacement bound")
        return dict(nominal_output_frames=nominal,
                    possible_pcm_output_frames=(nominal[0] - certified_backend_bound_frames,
                                                nominal[1] + certified_backend_bound_frames),
                    backend_bound_certified=True, hard_veto_supported=True)


def project_pair_index(outgoing_map: IntegerFrameMap, incoming_map: IntegerFrameMap,
                       outgoing_beats, incoming_beats, sample_rate: int, *,
                       outgoing_deck_start_frame=0, incoming_deck_start_frame=0):
    """Compare real observed beat indices under candidate maps before blending.

    `outgoing_beats` and `incoming_beats` are beat -> native source sample
    mappings referring to measured, metrically assigned events, not expected
    beats invented by the planner. Deck start offsets place the independent
    maps in the same output timeline. The result is a cheap mathematical
    ranking feature only: absent/ambiguous measured beats do not become matched
    events and a DSP-dependent failure cannot be certified from this table.
    """
    if type(sample_rate) is not int or sample_rate <= 0:
        raise ValueError("Invalid sample rate")
    if type(outgoing_deck_start_frame) is not int or type(incoming_deck_start_frame) is not int:
        raise ValueError("Deck positions require integer sample coordinates")
    a = {beat: outgoing_map.project(frame)+outgoing_deck_start_frame
         for beat, frame in outgoing_beats.items()}
    b = {beat: incoming_map.project(frame)+incoming_deck_start_frame
         for beat, frame in incoming_beats.items()}
    common = sorted(a.keys() & b.keys())
    rows = []
    for beat in common:
        delta = b[beat] - a[beat]
        rows.append(dict(beat=beat, outgoing_output_frame_nearest=round(a[beat]),
                         incoming_output_frame_nearest=round(b[beat]),
                         exact_delta_frames_numerator=delta.numerator,
                         exact_delta_frames_denominator=delta.denominator,
                         nominal_delta_seconds=float(delta/sample_rate)))
    return dict(events=rows, comparable_native_beats=len(common),
                unpaired_outgoing_beats=sorted(a.keys()-b.keys()),
                unpaired_incoming_beats=sorted(b.keys()-a.keys()),
                maximum_nominal_pair_difference_seconds=max(
                    (abs(row['nominal_delta_seconds']) for row in rows), default=None),
                detector_and_backend_bounds_certified=False,
                hard_veto=False, scope='exact observed native sample index in common output coordinates; nomination/ranking only until backend and detector bounds are proven')


@wraps(_original_template_rows)
def template_attack_rows_exact(audio, sample_rate, centres, templates, minimum_correlation=.65,
                               attack_band_hz=(100, 1400)):
    """Retain exactly the stock match and its *actual* 8 kHz sample location.

    Stock search target is round(centre*8000). Its old return expression
    `centre+(peak-search)/8000` inadvertently attaches the unquantized search
    centre's fractional residue to the matched PCM index. Recover the integer
    correlation-peak delta and add it to the same rounded target used by the
    search. Thresholds, correlation, alternative margin and eligibility are
    all kept; an unmatched search is not converted into an observation.
    """
    centres = tuple(centres)
    rows = _original_template_rows(audio, sample_rate, centres, templates,
                                    minimum_correlation=minimum_correlation,
                                    attack_band_hz=attack_band_hz)
    for row in rows:
        if "template_correlation" not in row:
            continue  # no searched PCM candidate (edge/context not available)
        centre = centres[row["index"]]
        delta = round((row["time"] - centre) * _TEMPLATE_RATE)
        found = round(centre * _TEMPLATE_RATE) + delta
        row["time"] = found / _TEMPLATE_RATE
    return rows


def project_attack_events(warp, sample_rate):
    """Compact planner diagnostics for exact source event sample coordinates.

    Distinguishes the grid/beat target from its image under the proposed map;
    the detector's sample spacing is resolution, not a certified error bound.
    """
    if type(sample_rate) is not int or sample_rate <= 0:
        raise ValueError("Invalid sample rate")
    actual_map = IntegerFrameMap.from_warp(warp)
    nominal_map = IntegerFrameMap.from_warp(warp, intended=True)
    origin = float(warp["trim_start_seconds"])
    rows = []
    for role, source in warp.get("source_kick_alignment", {}).items():
        for event in source.get("events", ()):
            absolute = float(event["source_seconds"])
            if not math.isfinite(absolute):
                raise ValueError("Nonfinite native source timestamp")
            fractional_source = (absolute - origin) * sample_rate
            source_frame = round(fractional_source)
            actual = actual_map.project(source_frame)
            nominal = nominal_map.project(source_frame)
            grid = float(event["output_seconds"])
            rows.append(dict(role=role, beat=event["beat"], source_frame=source_frame,
                             source_seconds=absolute,
                             source_coordinate_quantization_seconds=(source_frame-fractional_source)/sample_rate,
                             grid_target_seconds=grid,
                             nominal_map_output_seconds=float(nominal / sample_rate),
                             map_output_seconds=float(actual / sample_rate),
                             map_output_frame_numerator=actual.numerator,
                             map_output_frame_denominator=actual.denominator,
                             map_output_nearest_frame=round(actual),
                             nominal_grid_error_seconds=float(nominal / sample_rate)-grid,
                             mapped_grid_error_seconds=float(actual / sample_rate)-grid))
    return dict(available=True, sample_rate=sample_rate, events=rows,
                source_detector_resolution_seconds=1/_TEMPLATE_RATE,
                source_detector_error_bound_seconds=None,
                backend_uncertainty_bound_seconds=None, hard_veto=False,
                maximum_nominal_grid_error_seconds=max(
                    (abs(r["nominal_grid_error_seconds"]) for r in rows), default=None),
                maximum_mapped_grid_error_seconds=max(
                    (abs(r["mapped_grid_error_seconds"]) for r in rows), default=None),
                scope="exact rational piecewise map; detector accuracy and pitch-preserving backend displacement remain unbounded by this calculation")


def decompose_measured_audit(warp, sample_rate, audit):
    """Partition measured residual = mathematical offset + PCM-match residual.

    A whole-clip integer shift is included when present. Advanced nonlinear
    residual interpolation or copied attack islands requires separate modeling
    and is explicitly not represented by the keyframe-only decomposition.
    """
    if warp.get("fine_attack_timing") or warp.get("native_attack_preservation"):
        return dict(available=False, reason="advanced post-map audio edit; keyframe projection is not the final signal map")
    projected = project_attack_events(warp, sample_rate)
    by_role_beat = {(r["role"], r["beat"]): r for r in projected["events"]}
    phase = warp.get("constant_output_phase", {})
    advance = int(phase["advance_frames"]) if phase.get("applied") else 0
    rows = []
    for actual in audit.get("measured", ()):
        event = by_role_beat.get((actual["role"], actual["beat"]))
        if event is None:
            continue
        grid = float(actual["grid_output_seconds"])
        observed = float(actual["observed_seconds"])
        map_time = event["map_output_seconds"] - advance / sample_rate
        grid_to_map = map_time-grid
        map_to_pcm = observed-map_time
        rows.append(dict(role=actual["role"], beat=actual["beat"], view=actual.get("view"),
                         grid_target_seconds=grid, nominal_map_output_seconds=event["nominal_map_output_seconds"],
                         current_map_with_constant_shift_seconds=map_time,
                         observed_pcm_seconds=observed,
                         grid_to_map_seconds=grid_to_map, map_to_pcm_match_seconds=map_to_pcm,
                         grid_to_pcm_total_seconds=observed-grid,
                         closure_error_seconds=(grid_to_map+map_to_pcm)-(observed-grid)))
    return dict(available=True, events=rows, constant_shift_frames=advance,
                maximum_grid_to_map_seconds=max((abs(r["grid_to_map_seconds"]) for r in rows), default=None),
                maximum_map_to_pcm_match_seconds=max((abs(r["map_to_pcm_match_seconds"]) for r in rows), default=None),
                maximum_total_seconds=max((abs(r["grid_to_pcm_total_seconds"]) for r in rows), default=None),
                scope="map-to-PCM residual includes true backend displacement AND detector/template uncertainty; the two are not separated without independent ground truth")


@wraps(_original_rendered_audit)
def rendered_attack_audit_exact(path, warp, sample_rate):
    audit = _original_rendered_audit(path, warp, sample_rate)
    audit["exact_timing_decomposition"] = decompose_measured_audit(warp, sample_rate, audit)
    return audit


def isolated_drift_exact(source_path, output_path, warp, sample_rate):
    """Exact nominal-map target for stock isolated-attack fallback.

    Stock fallback used a secant across adjacent beat intervals to transform a
    small native offset. With asymmetric piecewise slopes, that secant is not
    the actual segment containing the attack. Use the immutable intended map.
    The same isolated-envelope recognizer and unchanged coverage conditions
    are retained. Current compensated output coordinates remain a diagnostic;
    they do not move the intended target used by the check or next correction.
    """
    if not warp.get("anchors"):
        return _original_transient_drift(source_path, output_path, warp, sample_rate)
    nominal = IntegerFrameMap.from_warp(warp, intended=True)
    current = IntegerFrameMap.from_warp(warp)
    measured, pending = [], []
    with sf.SoundFile(source_path) as source, sf.SoundFile(output_path) as rendered:
        if source.samplerate != sample_rate or rendered.samplerate != sample_rate:
            raise ValueError("Isolated PCM timing sample rate mismatch")

        def peak(file, centre):
            radius = round(.035 * sample_rate)
            centre_frame = round(centre * sample_rate)
            first = max(0, centre_frame-radius)
            file.seek(first)
            audio = file.read(2*radius+1, dtype="float32", always_2d=True)
            if not len(audio):
                return None, False
            envelope = uniform_filter1d(np.max(np.abs(audio), axis=1),
                                         max(1, round(.0005*sample_rate)))
            idx = int(np.argmax(envelope)); maximum = float(envelope[idx])
            outer = envelope[np.abs(np.arange(len(envelope))-idx)>round(.010*sample_rate)]
            good = bool(len(outer) and maximum>1e-5 and
                        maximum>4*float(np.mean(envelope)) and maximum>3*float(np.max(outer)))
            return first+idx, good

        for role in ("head", "tail"):
            mapping = warp["input_output_beat_mapping"][role]
            for i, point in enumerate(mapping[1:-1], 1):
                source_centre = point["source_seconds"]-warp["trim_start_seconds"]
                native_frame, native_ok = peak(source, source_centre)
                if not native_ok or not nominal.source[0] <= native_frame <= nominal.source[-1]:
                    pending.append(dict(role=role, beat=i, reason="no unambiguous isolated source/output attack"))
                    continue
                expected = float(nominal.project(native_frame)/sample_rate)
                observed_frame, output_ok = peak(rendered, expected)
                if not output_ok:
                    pending.append(dict(role=role, beat=i, reason="no unambiguous isolated source/output attack"))
                    continue
                left, right = mapping[i-1], mapping[i+1]
                rate = (right["source_seconds"]-left["source_seconds"])/(right["output_seconds"]-left["output_seconds"])
                old = point["output_seconds"]+(native_frame/sample_rate-source_centre)/rate
                actual = observed_frame/sample_rate
                measured.append(dict(role=role, beat=i, expected_seconds=expected,
                                     observed_seconds=actual, delay_seconds=actual-expected,
                                     grid_output_seconds=point["output_seconds"],
                                     source_frame=native_frame, observed_output_frame=observed_frame,
                                     original_secant_expected_seconds=old,
                                     secant_vs_exact_map_error_seconds=expected-old,
                                     actual_keyframe_map_output_seconds=float(current.project(native_frame)/sample_rate)))
    return dict(measured=measured, unverified=pending,
                maximum_measured_drift_seconds=max((abs(p["delay_seconds"]) for p in measured), default=None),
                measurement="isolated PCM amplitude-envelope peaks versus exact immutable nominal piecewise frame map",
                all_interior_beats_verified=bool(measured and not pending))


@contextmanager
def isolated_trial_exact_timing(*, exact_isolated_fallback=False):
    """Activate only for a deliberately separate trial; no global SDK edit.

    Import renderer functions inside the context, and never use this context
    alongside another renderer in the same Python process. Default changes
    only the proven template centre arithmetic and adds diagnostics. The
    isolated fallback correction can separately be enabled for validation.
    """
    if (kick_grid.template_attack_rows is not _original_template_rows or
            kick_grid.rendered_attack_audit is not _original_rendered_audit or
            sync.transient_drift is not _original_transient_drift):
        raise RuntimeError("Another timing adapter is already active")
    kick_grid.template_attack_rows = template_attack_rows_exact
    kick_grid.rendered_attack_audit = rendered_attack_audit_exact
    if exact_isolated_fallback:
        sync.transient_drift = isolated_drift_exact
    try:
        yield
    finally:
        kick_grid.template_attack_rows = _original_template_rows
        kick_grid.rendered_attack_audit = _original_rendered_audit
        sync.transient_drift = _original_transient_drift
