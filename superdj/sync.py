"""One integrated beat phase for both decks during a tempo-changing overlap."""

from __future__ import annotations

from bisect import bisect_right
from fractions import Fraction
import math
import numpy as np
import soundfile as sf
from scipy.ndimage import uniform_filter1d


def shared_clock(start_bpm: float, end_bpm: float, beats: int,
                 sample_rate: int) -> dict:
    """Smoothstep BPM in output time, inverted at shared quarter-beat controls.

    Duration is chosen for an integer number of beats. Both decks must consume
    the same controls, including the same integer output frames. A tempo value
    alone does not supply this phase lock. Input grids still need validation.
    """
    if (not all(math.isfinite(v) and v > 0 for v in (start_bpm, end_bpm))
            or isinstance(beats, bool) or not isinstance(beats, int) or beats < 4 or sample_rate < 8000):
        raise ValueError("SYNC needs positive BPM, an integer beat count and a valid sample rate")
    frames = round(beats * 120 / (start_bpm + end_bpm) * sample_rate)
    duration = frames / sample_rate
    # Quantisation changes the requested endpoints by far less than 0.001 BPM.
    scale = beats * 120 / (duration * (start_bpm + end_bpm))
    b0, b1 = start_bpm * scale, end_bpm * scale
    phase = np.arange(beats * 4 + 1, dtype=float) / 4
    low, high = np.zeros_like(phase), np.full_like(phase, duration)
    for _ in range(55):
        middle = (low + high) / 2
        z = middle / duration
        accumulated = duration / 60 * (b0 * z + (b1 - b0) * (z**3 - z**4 / 2))
        low = np.where(accumulated < phase, middle, low)
        high = np.where(accumulated >= phase, middle, high)
    output_frames = np.rint((low + high) / 2 * sample_rate).astype(np.int64)
    output_frames[0], output_frames[-1] = 0, frames
    if np.any(np.diff(output_frames) <= 0):
        raise ValueError("SYNC controls quantise to non-increasing frames")
    return {"start_bpm": b0, "end_bpm": b1, "beats": beats,
            "frames": frames, "duration_seconds": duration,
            "phase": phase.tolist(), "output_frames": output_frames.tolist(),
            "beat_output_frames": output_frames[::4].tolist(),
            "curve": "one integrated cubic smoothstep BPM curve, shared sample-frame beat phase",
            "pitch_preserved": True,
            "acoustic_alignment_verified": False}


def deck_controls(source_beats: np.ndarray, clock: dict, sample_rate: int, *, origin_frame: int = 0):
    """Map measured source beats to the common phase, including subbeat controls."""
    if len(source_beats) != clock["beats"] + 1:
        raise ValueError("Both decks must supply exactly the shared beat count")
    source = np.interp(clock["phase"], np.arange(len(source_beats)), source_beats)
    return source, (origin_frame + np.asarray(clock["output_frames"], dtype=np.int64)) / sample_rate


def project_source_frame(source_frame, source_controls, output_controls):
    """Project a source sample through the exact containing control interval."""
    if not source_controls[0] <= source_frame <= source_controls[-1]:
        raise ValueError("Source attack is outside the timing map")
    left = min(bisect_right(source_controls, source_frame) - 1, len(source_controls) - 2)
    source_start, source_end = source_controls[left:left + 2]
    output_start, output_end = output_controls[left:left + 2]
    return output_start + Fraction((source_frame - source_start) * (output_end - output_start),
                                   source_end - source_start)


def transient_drift(source_path, output_path, warp: dict, sample_rate: int) -> dict:
    """Conservative isolated-attack check independent of map arithmetic.

    Dense music often lacks an isolated peak at a predicted beat. Such beats
    remain unverified; never mistake the loudest nearby synth for a kick. This
    deliberately covers only isolated, prominent source/output transients.
    """
    measured, pending = [], []
    anchors = warp["anchors"]
    sources = [a["source_frame"] for a in anchors]
    intended = [a.get("intended_output_frame", a["output_frame"]) for a in anchors]
    output_start = warp.get("timing_audit_pcm_start_frame", 0)
    with sf.SoundFile(source_path) as source, sf.SoundFile(output_path) as rendered:
        if source.samplerate != sample_rate or rendered.samplerate != sample_rate:
            raise ValueError("Isolated PCM timing sample rate mismatch")

        def peak(file, centre_frame):
            radius = round(.035 * sample_rate)
            first = max(0, centre_frame - radius)
            last = min(file.frames, centre_frame + radius + 1)
            if first >= last:
                return None, False
            file.seek(first)
            audio = file.read(last - first, dtype="float32", always_2d=True)
            envelope = uniform_filter1d(np.max(np.abs(audio), axis=1),
                                        max(1, round(.0005 * sample_rate)))
            index = int(np.argmax(envelope))
            maximum = float(envelope[index])
            outer = envelope[np.abs(np.arange(len(envelope)) - index) > round(.010 * sample_rate)]
            isolated = bool(len(outer) and maximum > 1e-5 and
                            maximum > 4 * float(np.mean(envelope)) and
                            maximum > 3 * float(np.max(outer)))
            return first + index, isolated

        for role in ("head", "tail"):
            mapping = warp["input_output_beat_mapping"][role]
            for i, point in enumerate(mapping[1:-1], 1):
                centre = round((point["source_seconds"] - warp["trim_start_seconds"]) * sample_rate)
                source_frame, good_source = peak(source, centre)
                if good_source and sources[0] <= source_frame <= sources[-1]:
                    expected_frame = project_source_frame(source_frame, sources, intended) - output_start
                    actual_frame, good_output = peak(rendered, round(expected_frame))
                    if good_output:
                        measured.append({"role": role, "beat": i,
                            "expected_seconds": float(expected_frame / sample_rate),
                            "observed_seconds": actual_frame / sample_rate,
                            "delay_seconds": float((actual_frame - expected_frame) / sample_rate),
                            "grid_output_seconds": point["output_seconds"],
                            "source_frame": source_frame,
                            "observed_output_frame": actual_frame + output_start})
                        continue
                pending.append({"role": role, "beat": i, "reason": "no unambiguous isolated source/output attack"})
    return {"measured": measured, "unverified": pending,
            "maximum_measured_drift_seconds": max((abs(p["delay_seconds"]) for p in measured), default=None),
            "measurement": "isolated PCM amplitude-envelope peaks versus exact immutable nominal sample-frame map",
            "all_interior_beats_verified": bool(measured and not pending)}


def compensate_backend_drift(warp: dict, drift: dict, sample_rate: int, *, strength: float = 1.0,
                             refine_samples: bool = False) -> None:
    from .timing_safety import guarded_anchor_edit
    guarded_anchor_edit(warp,sample_rate,
        lambda:_compensate_backend_drift(warp,drift,sample_rate,strength=strength,refine_samples=refine_samples),
        stage='after backend compensation')


def _compensate_backend_drift(warp: dict, drift: dict, sample_rate: int, *, strength: float = 1.0,
                              refine_samples: bool = False) -> None:
    """Precompensate measured backend latency, retaining the intended beat map.

    Render again from the original float clip, never stretch an already warped
    result. A confirmed quarter-note clock only receives timing corrections
    at beats with an independently recognized, consistent front.
    """
    for role in ("head", "tail"):
        mapping = warp["input_output_beat_mapping"][role]
        if not mapping:
            continue
        grouped = {}
        for point in drift['measured']:
            if point['role'] == role and not point.get('witness_only'):
                frame = round(point['grid_output_seconds'] * sample_rate)
                grouped.setdefault(frame, []).append(point)
        if not grouped:
            continue
        beats = [round(point["output_seconds"] * sample_rate) for point in mapping]
        source = warp.get('source_kick_alignment', {}).get(role, {})
        if source.get('canonical_front_attack_templates_path'):
            corrections = {frame: _confirmed_backend_delay(grouped.get(frame, ()), sample_rate,
                                                            refine_samples=refine_samples)
                           for frame in beats[1:-1]}
        elif refine_samples:
            continue
        else:
            events = source.get('events')
            recognized = {round(event['output_seconds'] * sample_rate) for event in events or ()}
            # A source-supported grid can contain interpolated quarters.
            # Latency measured on adjoining hits cannot move those quarters.
            corrections = dict.fromkeys(beats[1:-1], 0.) if events is not None else {}
            for frame, rows in grouped.items():
                if beats[0] < frame < beats[-1] and (events is None or frame in recognized):
                    delays = [point['delay_seconds'] for point in rows]
                    corrections[frame] = (min(delays) + max(delays)) / 2
        corrections[beats[0]] = corrections[beats[-1]] = 0.0
        times = sorted(corrections)
        errors = [corrections[frame] for frame in times]
        for anchor in warp["anchors"]:
            if anchor["role"] == role + "_sync_control":
                target = anchor.get("intended_output_frame", anchor["output_frame"])
                adjustment = round(np.interp(target, times, errors) * sample_rate * strength)
                if adjustment:
                    anchor["intended_output_frame"] = target
                    anchor["output_frame"] -= adjustment
                    anchor["output_seconds"] = anchor["output_frame"] / sample_rate
    if any(b["output_frame"] <= a["output_frame"] for a, b in zip(warp["anchors"], warp["anchors"][1:])):
        raise ValueError("Acoustic compensation would make the timing map nonmonotonic")


def _confirmed_backend_delay(rows, sample_rate, *, refine_samples=False):
    """Only move a held grid control for a recognized, transportable front."""
    from .attack_candidate import pcm_front_error
    from .integrity import _timing_limit_exceeded

    if not any(row.get('measurement_identity') in {
        'canonical_causal_full_native_event', 'canonical_causal_24ms_native_front',
    } and row.get('view') in {'primary', 'initial_front'} for row in rows):
        return 0.0
    delays = [row['delay_seconds'] for row in rows]
    earliest, latest = min(delays), max(delays)
    # No single shift can fit both extremes within the unchanged PCM gate.
    tolerance = .003
    outside_tolerance = _timing_limit_exceeded(max(abs(earliest), abs(latest)), tolerance, reference_seconds=1.)
    if _timing_limit_exceeded(latest - earliest, 2 * tolerance, reference_seconds=1.):
        return 0.0
    native = [error / sample_rate for row in rows if (error := pcm_front_error(row)) is not None]
    if len(native) == 1:
        exact = native[0]
        if (outside_tolerance or refine_samples and abs(exact) <= .0005) and all(
            not _timing_limit_exceeded(abs(delay-exact), tolerance, reference_seconds=1.) for delay in delays
        ):
            return exact
    if refine_samples or not outside_tolerance:
        return 0.0
    return (earliest + latest) / 2
