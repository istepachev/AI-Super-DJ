"""Exact isolated-peak projection for the optional native pulse review.

Use the same projected source samples in the forecast and in the output
audit. The default renderer and its separate timing checks stay intact.
"""

from __future__ import annotations

from bisect import bisect_right
from fractions import Fraction
import numpy as np
import soundfile as sf
from scipy.ndimage import uniform_filter1d


def project_source_frame(source_frame, source_controls, output_controls):
    """Project a source sample through the exact containing control interval."""
    if not source_controls[0] <= source_frame <= source_controls[-1]:
        raise ValueError("Source attack is outside the timing map")
    left = min(bisect_right(source_controls, source_frame) - 1, len(source_controls) - 2)
    source_start, source_end = source_controls[left:left + 2]
    output_start, output_end = output_controls[left:left + 2]
    return output_start + Fraction((source_frame - source_start) * (output_end - output_start),
                                   source_end - source_start)


def isolated_peak(file, centre_frame, sample_rate):
    """One shared PCM measurement for the isolated attack route, before and after DSP."""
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


def isolated_source_targets(source, warp, role, sample_rate):
    """Yield the exact immutable target, or None when there is no isolated peak."""
    if source.samplerate != sample_rate:
        raise ValueError("Isolated PCM timing sample rate mismatch")
    sources = [a["source_frame"] for a in warp["anchors"]]
    intended = [a.get("intended_output_frame", a["output_frame"]) for a in warp["anchors"]]
    output_start = warp.get("timing_audit_pcm_start_frame", 0)
    for i, point in enumerate(warp["input_output_beat_mapping"][role][1:-1], 1):
        centre = round((point["source_seconds"] - warp["trim_start_seconds"]) * sample_rate)
        source_frame, good = isolated_peak(source, centre, sample_rate)
        target = None
        if good and sources[0] <= source_frame <= sources[-1]:
            target = project_source_frame(source_frame, sources, intended) - output_start
        yield i, point, source_frame, target


def transient_drift(source_path, output_path, warp: dict, sample_rate: int) -> dict:
    """Conservative isolated-attack check independent of map arithmetic.

    Dense music often lacks an isolated peak at a predicted beat. Such beats
    remain unverified; never mistake the loudest nearby synth for a kick. This
    deliberately covers only isolated, prominent source/output transients.
    """
    measured, pending = [], []
    output_start = warp.get("timing_audit_pcm_start_frame", 0)
    with sf.SoundFile(source_path) as source, sf.SoundFile(output_path) as rendered:
        if source.samplerate != sample_rate or rendered.samplerate != sample_rate:
            raise ValueError("Isolated PCM timing sample rate mismatch")

        for role in ("head", "tail"):
            targets = isolated_source_targets(source, warp, role, sample_rate)
            for i, point, source_frame, expected_frame in targets:
                if expected_frame is not None:
                    actual_frame, good_output = isolated_peak(rendered, round(expected_frame), sample_rate)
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
