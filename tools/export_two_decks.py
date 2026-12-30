"""Package distinct synchronized source decks with editable DJ.Studio transition curves."""

from __future__ import annotations

import argparse
from bisect import bisect_left
from copy import deepcopy
from dataclasses import dataclass
import hashlib
from datetime import datetime, timezone
from io import BytesIO
import json
import math
from pathlib import Path
import re
from statistics import median
import unicodedata
from uuid import NAMESPACE_URL, uuid4, uuid5
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
import soundfile as sf

from superdj.djstudio_review import wave_view
from superdj.storage_budget import validate_storage_path


def stable_key(*parts):
    return str(uuid5(NAMESPACE_URL, "superdj:transition/" + "/".join(map(str, parts))))


@dataclass(frozen=True)
class Media:
    path: Path
    filename: str
    sha256: str
    sample_rate: int
    frames: int
    channels: int
    size: int
    peak: float
    view: bytes
    pcm: str

    @classmethod
    def read(cls, path, filename_stem):
        path = Path(path).resolve(strict=True)
        suffix = path.suffix.lower()
        if suffix not in (".wav", ".flac"):
            raise ValueError(f"Expected a lossless WAV or FLAC: {path.name}")
        with sf.SoundFile(path) as source:
            if source.channels not in (1, 2) or not 1 <= source.frames <= 120 * source.samplerate:
                raise ValueError(f"Expected at most 120 seconds of mono or stereo: {path.name}")
            audio = source.read(dtype="float32", always_2d=True)
            rate = source.samplerate
        if (not np.isfinite(audio).all() or np.max(np.abs(audio)) >= 1 or not np.any(audio)):
            raise ValueError(f"Expected audible, finite, unclipped PCM in {path.name}")
        pcm = hashlib.sha256(np.ascontiguousarray(audio, dtype="<f4")).hexdigest()
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        return cls(path, filename_stem + suffix, digest, rate, len(audio), audio.shape[1],
                   path.stat().st_size, float(np.max(np.abs(audio))), wave_view(audio, rate), pcm)

    @property
    def duration(self):
        return self.frames / self.sample_rate

    @property
    def key(self):
        return "file_" + self.sha256


def make_grid(duration, bpm, measured=None):
    if not math.isfinite(bpm) or bpm <= 0:
        raise ValueError("Invalid diagnostic BPM")
    if measured is None:
        count = max(1, round(duration * bpm / 60))
        return [duration * index / count for index in range(count + 1)]
    measured = [float(value) for value in measured]
    if not measured:
        return make_grid(duration, bpm)
    if any(not math.isfinite(value) for value in measured) or any(
        start >= end for start, end in zip(measured, measured[1:])
    ):
        raise ValueError("Target attack grid must be finite and strictly increasing")
    if measured[0] < -1e-8 or measured[-1] > duration + 1e-5:
        raise ValueError("Target attack grid falls outside the archived audio")
    times = [0.0, *(value for value in measured if 1e-8 < value < duration - 1e-8)]
    step = 60 / bpm
    while times[-1] + step < duration - step / 2:
        times.append(times[-1] + step)
    return [*times, duration]


def beat_rows(times, beat_zero=0):
    result = [{"nr": index - beat_zero, "time": time, "originalTime": time,
             "type": -1, "phraseNr": -1, "energyLevelNr": -1}
            for index, time in enumerate(times)]
    result[-1].update(originalTime=0, type=65536)
    return result


def cue_point(key, index, seconds, label=""):
    return {"beat": index, "time": seconds, "length": 0, "type": 5 if label else 0,
            "name": label, "cueKey": stable_key(key, index, seconds, label)}


def blank_cue():
    return {"beat": -1, "time": -1, "length": 0, "type": 0, "name": "", "cueKey": ""}


def cue_data(key, times, in_ix, out_ix, title, markers, *, beat_zero=0):
    # System cues use array indexes; named arrows use native beat ordinals.
    hot = [cue_point(key, in_ix - beat_zero, times[in_ix], title)] if in_ix >= beat_zero else []
    for label, seconds in markers.items():
        seconds = float(seconds)
        if not math.isfinite(seconds) or not 0 <= seconds <= times[-1]:
            raise ValueError(f"{title}: marker {label!r} is outside the clip")
        after = min(bisect_left(times, seconds), len(times) - 1)
        if after == 0 or seconds == times[after]:
            beat = after
        else:
            before = after - 1
            beat = before + (seconds - times[before]) / (times[after] - times[before])
        hot.append(cue_point(key, beat - beat_zero, seconds, str(label)))
    if len(hot) > 12:
        raise ValueError(f"{title}: DJ.Studio template accepts twelve named cues")
    return {"loopMode": 0,
            "systemCuePoints": [cue_point(key, in_ix, times[in_ix]), cue_point(key, out_ix, times[out_ix])],
            "hotCuePoints": [*hot, *(blank_cue() for _ in range(12 - len(hot)))],
            "memCuePoints": [blank_cue()]}


def beat_grid_bpm(times):
    intervals = [end - start for start, end in zip(times, times[1:])]
    if len(intervals) > 1 and intervals[-1] < median(intervals[:-1]) / 2:
        intervals.pop()
    return 60 * len(intervals) / sum(intervals)


def audio_record(template, media, times, title, artist, beat_zero):
    record = deepcopy(template)
    effective_bpm = beat_grid_bpm(times)
    suffix = media.path.suffix.lower()
    record.update(key=media.key, name=title, href="", fileHash=media.sha256, size=media.size,
                  type="audio/wav" if suffix == ".wav" else "audio/flac", duration=media.duration,
                  sampleRate=media.sample_rate, autoGainCalculated=True, autoGain=1,
                  bpm=effective_bpm, camelotKey=-1, noteKey=-1, originalCamelotKey=-1,
                  pictureType="", image={"type": ""}, image64={"type": ""},
                  image512={"type": ""}, imageUrl="", imageContentHash="",
                  importLocation=media.filename, beatDataSource="manual", beatData=beat_rows(times, beat_zero),
                  phraseData=[], energyLevelData=[], hasFullQualityStems=False, didTrackStemSplit=False)
    record["tag"] = {key: "" for key in template["tag"]}
    record["tag"].update(artist=artist, title=title, premium=False)
    record["cueData"] = cue_data(media.key, times, 0, len(times) - 1, title, {}, beat_zero=beat_zero)
    record["externalRec"] = {"UUID": media.sha256, "fileLocationPath": "", "lastKnownFilePath": ""}
    record["bpmLine"] = [{"time": time, "beatNr": index, "value": effective_bpm, "flags": 0}
                         for index, time in ((0, 0), (len(times) - 1, media.duration))]
    record["beatGrids"] = [{"beatDataSource": "manual", "madeOn": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
                            "transientScore": 0, "bpm": effective_bpm, "minBpm": effective_bpm,
                            "maxBpm": effective_bpm, "averageBpm": effective_bpm,
                            "beatDivideCount": 4, "barDivideCount": 4, "startAnchorIx": 0,
                            "endAnchorIx": len(times) - 1, "beatMapType": 0,
                            "trackStructureKey": media.key + "/manual", "bpmMultiplier": 1,
                            "customBpm": -1}]
    return record


def mix_record(template, media, times, slot, lane, title, markers, incoming_ix, outgoing_ix, beat_zero):
    record = deepcopy(template)
    rows = beat_rows(times, beat_zero)
    mix_map = [{"time": start, "duration": end - start, "trackBeatIx": index}
               for index, (start, end) in enumerate(zip(times, times[1:]))]
    mix_map.append({"time": media.duration, "duration": 0, "trackBeatIx": len(times) - 1})
    record.update(libraryKey=media.key, beatDataSource="", beatData=rows, mixMap=mix_map,
                  gridBpm=beat_grid_bpm(times), mixBpm=-1, pitch=0,
                  trackOutputGain=0, autoGainLocked=True, cutData=[], automations=[], trackEffects=[],
                  structureKey=stable_key("structure", media.key, slot, lane), phraseData=[], energyLevelData=[],
                  cueData=cue_data(f"{media.key}/{slot}/{lane}", times, incoming_ix, outgoing_ix, title, markers, beat_zero=beat_zero))
    return record


CONTROLS = {"volume": ("AE_ManualVolume", -50, 6),
            "eq-low": ("AE_Bass_Manual", 0.00316, 1.96),
            "eq-mid": ("AE_Mid_Manual", 0.00316, 1.96),
            "eq-high": ("AE_High_Manual", 0.00316, 1.96)}


def native_curve(control_name, points, beats):
    _, minimum, maximum = CONTROLS[control_name]
    result = []
    for beat, value in points:
        beat, value = float(beat), float(value)
        if not math.isfinite(beat) or not math.isfinite(value) or not 0 <= beat <= beats:
            raise ValueError(f"Invalid {control_name} automation point")
        if result and beat <= result[-1]["time"]:
            raise ValueError(f"{control_name} automation must be strictly ordered")
        result.append({"time": beat, "value": min(maximum, max(minimum, value)),
                       "flags": 0, "skew": 0, "slope": 0})
    if len(result) < 2 or result[0]["time"] != 0 or result[-1]["time"] != beats:
        raise ValueError(f"{control_name} automation must cover the full overlap")
    return {"controlName": control_name, "autoGenerated": False, "points": result}


def transition(template, previous_index, beats, disabled, curves=None):
    record = deepcopy(template)
    curves = curves or {}
    if curves and (set(curves) != {"a", "b"} or set(curves["a"]) != set(curves["b"]) or
                   not set(curves["a"]) <= set(CONTROLS)):
        raise ValueError("The two decks must have valid automation for matching controls")
    controls = [control for control in CONTROLS if control in curves.get("a", {})]
    record.update(mixTrackKey=str(previous_index), duration=beats, bpmLineMode=2,
                  locked=disabled, isDisabled=disabled,
                  effects=[{"effectName": CONTROLS[control][0], "effectParams": {}} for control in controls],
                  primaryAutomation=[native_curve(control, curves["a"][control], beats) for control in controls],
                  secondaryAutomation=[native_curve(control, curves["b"][control], beats) for control in controls],
                  manual=True, transitionType="HeaderEQ", keepAutomation=True)
    return record


def normalized_song_label(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def source_pair(sources):
    if not isinstance(sources, dict) or set(sources) != {"a", "b"}:
        raise ValueError("Declare one distinct song for deck a and deck b in sources")
    song_labels = []
    for lane in ("a", "b"):
        info = sources[lane]
        if not all(isinstance(info.get(key), str) and info[key].strip()
                   for key in ("id", "artist", "title")):
            raise ValueError(f"Deck {lane.upper()} needs verified source id, artist and title")
        song_labels.append(normalized_song_label(f"{info['artist']} {info['title']}"))
    if sources["a"]["id"].casefold() == sources["b"]["id"].casefold() or song_labels[0] == song_labels[1]:
        raise ValueError("Decks A and B must contain different recordings")
    return sources


def checked_declared_deck(row, sources, lane):
    expected = sources[lane]
    declared_id = str(row.get(f"deck_{lane}_source_id", expected["id"]))
    old_label = row.get(f"deck_{lane}_artist")
    if declared_id != expected["id"] or (old_label and normalized_song_label(old_label) not in {
        normalized_song_label(expected["artist"]),
        normalized_song_label(f"{expected['artist']} {expected['title']}")
    }):
        raise ValueError(f"Variant {row['number']}: deck {lane.upper()} is outside the declared pair")
    return row[f"deck_{lane}"]


def deck_grid(duration, overlap, offset, bpm):
    """Keep the shared measured clock and place inferred beats only in solo context."""
    if not math.isfinite(offset) or offset < 0 or offset + overlap[-1] > duration + 1e-5:
        raise ValueError("Shared overlap falls outside the deck audio")
    step = 60 / bpm
    lead = []
    duration_tol = 1e-7
    if offset < duration_tol:
        offset = 0.
    time = offset - step
    while time > duration_tol:
        lead.append(time)
        time -= step
    if offset > duration_tol:
        lead.append(0.)
    before = len(lead)
    clipped_overlap = [min(duration, offset + time) for time in overlap]
    after = before + len(overlap) - 1
    tail = []
    time = clipped_overlap[-1] + step
    while time < duration - step / 2:
        tail.append(time)
        time += step
    if duration - clipped_overlap[-1] > duration_tol:
        tail.append(duration)
    else:
        clipped_overlap[-1] = duration
    return [*reversed(lead), *clipped_overlap, *tail], before, after


def recorded_curve_projection(recorded, beats):
    """Replay broad gain laws from archived evidence without running any DSP."""
    from superdj.mixing import envelopes
    from superdj.mid_energy import apply_report
    from superdj.zhilin import reference_profile

    frequency = recorded.get("frequency_processing") or {}
    if recorded.get("beats") != beats or not frequency or recorded.get("overlap_frames", 0) <= 0:
        raise ValueError("Archived processing belongs to a different overlap")
    points = np.linspace(0, beats, 4 * beats + 1)
    phase = points / beats
    style = frequency.get("style", "default")
    whole_spectrum = recorded.get("whole_spectrum_handoff") or frequency.get("whole_spectrum_handoff")
    if whole_spectrum is not None:
        gains, _ = envelopes(len(points), beats, beat_phase=phase, style=style,
                             whole_spectrum_handoff=whole_spectrum)
        curves = {lane: {"volume": list(zip(points.tolist(), (
            20 * np.log10(np.maximum(10 ** (-50 / 20), gains[f"mid_{side}"][:, 0]))
        ).tolist()))} for lane, side in (("a", "out"), ("b", "in"))}
        return curves, {"kind": "recorded_whole_spectrum_fader_sampling", "controls": ["volume"]}

    reference = None
    if style == "zhilin":
        reference = reference_profile()
        if frequency.get("profile_sha256") != reference["profile_sha256"]:
            raise ValueError("Stored and active Zhilin reference fingerprints differ")
    handoff_windows = recorded.get("handoff_windows") or frequency.get("handoff_windows_shared_beats")
    bass_handoff = recorded.get("bass_handoff_beats")
    if not (handoff_windows or {}).get("bass") and bass_handoff is None:
        if style == "zhilin":
            bass_handoff = frequency.get("bass_handoff_beats")
        elif frequency.get("bass_handoff_fraction"):
            handoff_windows = {**(handoff_windows or {}),
                               "bass": [value * beats for value in frequency["bass_handoff_fraction"]]}
    mid_handoff = recorded.get("mid_handoff_bars", frequency.get("mid_handoff_bars_override"))
    gains, _ = envelopes(len(points), beats, beat_phase=phase, style=style, profile=reference,
                         tonal_conflict=bool(frequency.get("tonal_conflict_risk")),
                         bass_handoff_beats=bass_handoff, mid_handoff_bars=mid_handoff,
                         handoff_windows=handoff_windows)
    adaptive = frequency.get("adaptive_mid_energy") or {}
    if adaptive.get("applied"):
        if adaptive.get("frames") != recorded["overlap_frames"]:
            raise ValueError("Stored middle frequency evidence belongs to a different overlap")
        gains = apply_report(gains, {"adaptive_mid_energy": {**adaptive, "frames": len(points)}})
    bands = {"eq-low": "bass", "eq-mid": "mid", "eq-high": "high"}
    curves = {lane: {control: list(zip(points.tolist(), gains[f"{band}_{side}"][:, 0].tolist()))
                     for control, band in bands.items()}
              for lane, side in (("a", "out"), ("b", "in"))}
    return curves, {"kind": "recorded_broad_eq_projection", "controls": list(bands),
                    "reference_sha256": frequency.get("profile_sha256"),
                    "independent_mid_power_retained": bool(adaptive.get("applied")),
                    "separate_estimated_percussion_unrepresented": bool(
                        (frequency.get("percussion_processing") or {}).get("executed")),
                    "selective_mid_cells_unrepresented": bool(
                        (frequency.get("selective_mid_energy") or {}).get("applied")),
                    "vocal_treatment_unrepresented": bool(
                        (recorded.get("vocal_processing") or {}).get("executed"))}


def track_curves(row, evidence, beats):
    if row.get("automation"):
        if not row.get("automation_source"):
            raise ValueError("Supplied automation needs provenance")
        return row["automation"], {"kind": "supplied_curves", "source": row["automation_source"]}
    if evidence is not None:
        return recorded_curve_projection(evidence, beats)
    if row.get("diagnostic_no_mix") is True:
        return {}, {"kind": "unmixed_deck_comparison"}
    raise ValueError(f"Variant {row['number']} needs recorded automation evidence")


def build(template_path, manifest, output, evidence):
    output = Path(output).absolute()
    validate_storage_path(output)
    if output.resolve() != output or output.suffix.lower() != ".djs":
        raise ValueError("Use a new local .djs destination with no redirected components")
    numbers = [int(row["number"]) for row in manifest["variants"]]
    if (len(numbers) != len(set(numbers)) or not 1 <= len(numbers) <= 24
            or min(numbers) < 1 or not manifest["name"].strip()):
        raise ValueError("Expected a name and one to 24 different positive variant numbers")
    if output.exists():
        raise FileExistsError(output)
    if not output.parent.is_dir():
        raise FileNotFoundError(output.parent)
    with ZipFile(template_path) as template:
        project = json.loads(template.read("mixdata.json"))
        settings = json.loads(template.read("settings.json"))
    audio_template, mix_template, transition_template = (
        project["audio"][0], project["mix"][0], project["autoEffects"][0]
    )
    sources = source_pair(manifest.get("sources"))
    project.update(audio=[], mix=[], autoEffects=[], jingles=[], trackEffects=[], duration=0,
                   name=manifest["name"], isCanvasMode=False)
    for control in project["controlDefaults"]:
        if control["controlName"] == "production_effects_limiter_enabled":
            control["value"] = 0
    settings["showCueTypes"] = "1|2|3|5"
    media_by_path, media_by_key, roles_by_key, slots = {}, {}, {}, []

    def add_media(path, stem):
        resolved = Path(path).resolve(strict=True)
        if resolved not in media_by_path:
            media_by_path[resolved] = Media.read(resolved, stem)
        return media_by_path[resolved]

    for row in sorted(manifest["variants"], key=lambda item: int(item["number"])):
        number = int(row["number"])
        row_name = row.get("name_visual", row["name"])
        title = f"#{number:02d} {row_name}"
        bpm = float(row.get("bpm", 120))
        lanes = {lane: add_media(checked_declared_deck(row, sources, lane), f"round_{number:02d}_{lane}")
                 for lane in ("a", "b")}
        if lanes["a"].key == lanes["b"].key or lanes["a"].pcm == lanes["b"].pcm:
            raise ValueError(f"{title}: decks resolve to the same media")
        if lanes["a"].sample_rate != lanes["b"].sample_rate:
            raise ValueError(f"{title}: deck sample rates disagree")
        offsets = {lane: float(row.get(f"deck_{lane}_overlap_start_seconds", 0)) for lane in lanes}
        measured = row.get("beats_seconds")
        evidence_row = row.get("transition") or evidence.get(number)
        if evidence_row is not None and any(
            evidence_row.get(key) not in (None, sources[lane]["id"])
            for key, lane in (("from", "a"), ("to", "b"))
        ):
            raise ValueError(f"{title}: recorded automation belongs to a different source pair")
        if not measured or len(measured) < 2 or abs(float(measured[0])) > 1e-8:
            raise ValueError(f"{title}: provide the exact shared clock as beats_seconds")
        shared_frames = (evidence_row or {}).get("overlap_frames")
        if shared_frames is None:
            duration = float(row.get("overlap_duration_seconds", measured[-1]))
        else:
            duration = shared_frames / lanes["a"].sample_rate
        if not math.isfinite(duration) or not 0 < duration <= 120 or not 1 <= bpm <= 999:
            raise ValueError("Invalid overlap duration or tempo")
        overlap = make_grid(duration, bpm, measured)
        beats = len(overlap) - 1
        if len(overlap) != len(measured):
            raise ValueError("The submitted overlap must include both endpoints")
        if not math.isclose(overlap[-1], float(measured[-1]), abs_tol=0.25 / lanes["a"].sample_rate):
            raise ValueError(f"{title}: the supplied grid does not reach the exact overlap end")
        curves, curve_info = track_curves(row, evidence_row, beats)
        kind = curve_info["kind"]
        caption = {"recorded_broad_eq_projection": "EQ-проекция",
                   "recorded_whole_spectrum_fader_sampling": "Записанный фейдер",
                   "supplied_curves": "Автоматизация",
                   "unmixed_deck_comparison": "Без расчёта микса"}[kind]
        for lane, media in lanes.items():
            if roles_by_key.setdefault(media.key, lane) != lane:
                raise ValueError(f"{title}: one source asset was assigned to both A and B")
            times, start_ix, end_ix = deck_grid(media.duration, overlap, offsets[lane], bpm)
            if end_ix - start_ix != beats:
                raise ValueError(f"{title}: the local deck clock lost an overlap beat")
            if media.key not in media_by_key:
                info = sources[lane]
                media_by_key[media.key] = media
                project["audio"].append(audio_record(audio_template, media, times,
                                                      info["title"], info["artist"], start_ix))
            if project["mix"]:
                between_decks = lane == "b"
                project["autoEffects"].append(transition(
                    transition_template, len(project["mix"]) - 1,
                    beats if between_decks else 0, not between_decks, curves if between_decks else None))
            lane_title = f"{title} | {lane.upper()} | {caption}"
            common_markers = row.get("marker_seconds_visual", row.get("marker_seconds", {}))
            markers = {**common_markers, **row.get(f"marker_seconds_{lane}", {})}
            if not all(0 <= float(value) <= duration + 1e-8 for value in markers.values()):
                raise ValueError(f"{title}: marker lies outside the shared overlap")
            deck_markers = {name: min(media.duration, offsets[lane] + float(time))
                            for name, time in markers.items()}
            project["mix"].append(mix_record(
                mix_template, media, times, number, lane, lane_title, deck_markers,
                0 if lane == "a" else start_ix, start_ix if lane == "a" else len(times) - 1, start_ix))
        slot_duration = offsets["a"] + lanes["b"].duration - offsets["b"]
        slots.append({"number": number, "name": row_name, "start_seconds": project["duration"],
                      "overlap_start_seconds": project["duration"] + offsets["a"],
                      "duration_seconds": slot_duration, "overlap_seconds": duration, "beats": beats,
                      "source_a": sources["a"]["id"], "source_b": sources["b"]["id"],
                      "automation": curve_info})
        project["duration"] += slot_duration

    if not project["mix"]:
        raise ValueError("Manifest contains no eligible media for this project")
    bpms = [record["gridBpm"] for record in project["mix"]]
    project.update(trackCount=len(project["mix"]), minBpm=min(bpms), maxBpm=max(bpms))
    partial = output.with_name(f".{output.stem}.{uuid4().hex}.partial")
    validate_storage_path(partial)
    try:
        with ZipFile(partial, "x", compression=ZIP_DEFLATED, compresslevel=3) as archive:
            for media in media_by_key.values():
                compression = ZIP_STORED if media.path.suffix.lower() == ".flac" else ZIP_DEFLATED
                archive.write(media.path, "audioV2/" + media.filename, compress_type=compression)
                archive.writestr("meta/" + media.key + ".view", media.view)
            archive.writestr("mixdata.json", json.dumps(project, ensure_ascii=False, allow_nan=False))
            archive.writestr("settings.json", json.dumps(settings, ensure_ascii=False, allow_nan=False))
        checks = verify(partial, project, media_by_key)
        partial.rename(output)
    finally:
        partial.unlink(missing_ok=True)
    return {"path": str(output), "slots": slots, **checks}


def verify(path, expected, media_by_key):
    with ZipFile(path) as archive:
        if len(archive.namelist()) != len(set(archive.namelist())) or archive.testzip() is not None:
            raise ValueError("Archive member integrity failed")
        actual = json.loads(archive.read("mixdata.json"))
        if actual != expected or len(actual["autoEffects"]) != actual["trackCount"] - 1:
            raise ValueError("Archive project structure changed during serialization")
        for index, track in enumerate(actual["mix"]):
            media = media_by_key[track["libraryKey"]]
            cues = track["cueData"]["systemCuePoints"]
            if track["mixMap"][0]["time"] != 0 or track["mixMap"][-1]["time"] != media.duration:
                raise ValueError("Clip starts or ends outside its stored sample span")
            if any(row["duration"] <= 0 for row in track["mixMap"][:-1]):
                raise ValueError("Invalid native project time map")
            if index % 2 == 0:
                if cues[0]["time"] != 0 or track["libraryKey"] == actual["mix"][index + 1]["libraryKey"]:
                    raise ValueError("A/B placements or distinct deck media did not survive the archive")
            elif cues[1]["time"] != media.duration:
                raise ValueError("Incoming deck tail truncated")
            if index < len(actual["autoEffects"]):
                placement = actual["autoEffects"][index]
                if placement["mixTrackKey"] != str(index) or placement["bpmLineMode"] != 2 or (
                    index % 2 == 1 and (not placement["isDisabled"] or placement["duration"] != 0)
                ) or (
                    index % 2 == 0 and (placement["isDisabled"] or placement["duration"] <= 0)
                ):
                    raise ValueError("Incorrect transition placement or synchronization mode")
                if index % 2 == 0:
                    incoming = actual["mix"][index + 1]
                    beats = placement["duration"]
                    out_start = cues[1]["beat"]
                    in_start = incoming["cueData"]["systemCuePoints"][0]["beat"]
                    if placement["locked"]:
                        raise ValueError("Active transition automation is locked in the editor")
                    phases = []
                    for lane, start in ((track, out_start), (incoming, in_start)):
                        grid = [row["time"] for row in lane["mixMap"][start:start + beats + 1]]
                        if len(grid) != beats + 1:
                            raise ValueError("Missing native points within the shared overlap")
                        phases.append(np.asarray(grid) - grid[0])
                    if not np.allclose(*phases, rtol=0, atol=.25/media.sample_rate):
                        raise ValueError("The archived decks no longer share the overlap phase grid")
        for record in actual["audio"]:
            media = media_by_key[record["key"]]
            payload = archive.read("audioV2/" + record["importLocation"])
            if hashlib.sha256(payload).hexdigest() != media.sha256:
                raise ValueError("Archived audio differs from the original render")
            with sf.SoundFile(BytesIO(payload)) as sound:
                if (sound.samplerate, sound.frames, sound.channels) != (
                    media.sample_rate, media.frames, media.channels
                ) or sum(len(block) for block in sound.blocks(blocksize=65536)) != media.frames:
                    raise ValueError("Embedded audio decode failed")
            if archive.read("meta/" + media.key + ".view") != media.view:
                raise ValueError("Incorrect embedded waveform data")
    return {"embedded_audio_count": len(media_by_key), "archive_and_complete_decode_verified": True,
            "native_application_import_verified": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", "--visual", required=True, type=Path)
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    evidence = {}
    if args.evidence is not None:
        records = json.loads(args.evidence.read_text(encoding="utf-8-sig"))["archived_overlaps"]
        evidence = {int(row["number"]): row["transition"] for row in records}
        if len(evidence) != len(records):
            raise ValueError("Duplicate numbered recipes in archived evidence")
    result = build(args.template, manifest, args.output, evidence)
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
