"""Local CLI for one source interval or an outgoing/incoming pair. Never renders or edits audio.

Use python -B -m tools.review_source_pulses request.json result.json. Supply
stereo audio and a time-aligned drum estimate, or the local review separator.
Optional target_quarter_frames carries the intended deck clock including its
terminal boundary, in samples at the same rate. Without it, spacing uses
the supplied source grid as a hypothetical target. For a pair specify only
outgoing (tail), incoming (head) and a shared target_quarter_frames array.
Set coverage_only=true on the root request to prioritize inspection before
source separation. This mode returns no measured grid or timing clearance.
Set attack_review=true on each source for extra stereo and shifted-guide
measurements. Fading repeats are reported separately for the first crop.
These are inspection times, separate from the primary clock.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

from superdj.resource_limits import limit_scope


def _native(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(type(value).__name__)


def _digest(x):
    return hashlib.sha256(x.astype("<f4",copy=False).tobytes()).hexdigest()


def _metrics(observed):
    cols = [sum(x.get("frame") is not None and not x.get("clipped")
                for x in observed[k::4]) for k in range(4)]
    beats = len(observed)//4
    return dict(quarter_positions=beats, observed_per_subdivision=cols,
                missing_quarters=[i+1 for i,r in enumerate(observed[::4])
                                  if r.get("frame") is None or r.get("clipped")])


def review(spec, *, devices=(), separate=None, _patches=None, _bass=None):
    import numpy as np
    import soundfile as sf
    from superdj.history import content_hash
    from superdj.pulse_clock import subdivision_guides
    from superdj.pulse_consensus import analysis_windows, context_consensus, minimum_preroll
    from superdj.pulse_reclock import compare_search
    from superdj.review_events import analyze_percussion

    if "bass_preview" in spec:
        raise ValueError("Request a bass preview on the pair, not the individual source")
    preview = spec.get("coverage_only", False)
    if type(preview) is not bool:
        raise ValueError("coverage_only must be a boolean")
    inspect_attacks = spec.get("attack_review", False)
    if type(inspect_attacks) is not bool or (inspect_attacks and preview):
        raise ValueError("attack_review requires a full review")
    attack_crops, instrument_crops = [], []
    changes = spec.get("repeated_changes", False)
    if type(changes) is not bool:
        raise ValueError("repeated_changes must be a boolean")
    borders = spec.get("inspect_borders", False)
    if type(borders) is not bool or (borders and not changes):
        raise ValueError("inspect_borders requires repeated_changes")
    texture = spec.get("texture_reference")
    if "texture_reference" in spec and (
            not isinstance(texture, dict) or "quarter_frames" not in texture
            or set(texture) - {"quarter_frames", "exclude", "component", "step", "verify"}):
        raise ValueError("Expected reference quarters and optional texture settings")
    samples = spec.get("sample_search", None)
    if "sample_search" in spec and (
            not isinstance(samples, dict) or set(samples)-{"slots", "verify"}
            or type(samples.get("verify", True)) is not bool
            or ("slots" in samples and not isinstance(samples["slots"], list))):
        raise ValueError("Expected sample_search with optional slots and verify")
    local_check = spec.get("local_rises", False)
    if type(local_check) is not bool:
        raise ValueError("local_rises must be a boolean")
    verify_rises = spec.get("verify_rises", False)
    if type(verify_rises) is not bool or (verify_rises and not local_check):
        raise ValueError("verify_rises requires local_rises")
    spacing_check = spec.get("repeated_spacing", False)
    if type(spacing_check) is not bool:
        raise ValueError("repeated_spacing must be a boolean")
    if texture is not None and type(texture.get("verify", False)) is not bool:
        raise ValueError("texture_reference.verify must be a boolean")
    phase_check = spec.get("review_phase", False)
    if type(phase_check) is not bool or (phase_check and (not spacing_check or texture is None)):
        raise ValueError("review_phase requires repeated_spacing and texture_reference")
    tap_check = spec.get("bass_taps", False)
    if type(tap_check) is not bool:
        raise ValueError("bass_taps must be a boolean")
    rhythm_check = spec.get("rhythmic_intervals", False)
    if type(rhythm_check) is not bool or (rhythm_check and not preview):
        raise ValueError("rhythmic_intervals is a boolean coverage preview option")
    stereo_intervals = spec.get("stereo_intervals", False)
    if type(stereo_intervals) is not bool or (stereo_intervals and not rhythm_check):
        raise ValueError("stereo_intervals requires a rhythmic_intervals preview")
    if preview and (spec.get("drums") is not None or any(spec.get(k) for k in (
            "phase_probe", "instrumental_views", "relative_review",
            "sharp_review", "compare_bar_clock"))):
        raise ValueError("Coverage preview is source only")
    path = Path(spec["source"])
    stem = spec.get("drums")
    extra = spec.get("instrumental_views", False)
    probe = spec.get("phase_probe", False)
    stereo = spec.get("source_fronts", True)
    if type(stereo) is not bool:
        raise ValueError("source_fronts must be a boolean")
    relative = spec.get("relative_review", False)
    if type(relative) is not bool:
        raise ValueError("relative_review must be a boolean")
    sharp = spec.get("sharp_review", False)
    if type(sharp) is not bool:
        raise ValueError("sharp_review must be a boolean")
    by_bars = spec.get("compare_bar_clock", False)
    if type(by_bars) is not bool:
        raise ValueError("compare_bar_clock must be a boolean")
    if by_bars and ("quarter_frames" not in spec or not isinstance(spec.get("model"), dict)
                    or not {"beats", "downbeats"} <= spec["model"].keys()):
        raise ValueError("Comparing an explicit clock requires beat and downbeat labels")
    if type(probe) is not bool:
        raise ValueError("phase_probe must be a boolean")
    if type(extra) is not bool or (extra and stem is not None):
        raise ValueError("Instrumental views require the local multi-output separator")
    rate = spec["rate"]
    meter = spec["beats_per_bar"]
    role = spec["role"]
    search = None
    if "quarter_frames" in spec:
        q = np.asarray(spec["quarter_frames"])
    else:
        # Recover candidate guides only on explicit request. Use the
        # supplied bar indices, never select a conveniently passing cue.
        from superdj.pulse_meter import metrical_clock
        model = spec["model"]
        search = metrical_clock(model["beats"], model["downbeats"], model["bpm"],
                                rate, beats_per_bar=meter)
        start, count = spec["first_bar_index"], spec["bar_count"]
        if (type(start) is not int or type(count) is not int or min(start,count-1)<0
                or start+count>search["observed_bars"]):
            raise ValueError("Invalid model bar interval")
        q = np.asarray(search.pop("quarter_frames")[start*meter:(start+count)*meter+1])
        search["first_bar_index"] = start
    if (type(rate) is not int or not 16000<=rate<=192000 or
            type(meter) is not int or meter not in (3,4) or role not in ("head","tail")
            or q.ndim!=1 or not 2<=len(q)<=257):
        raise ValueError("Invalid clock, meter or role")
    explicit = "subdivision_frames" in spec
    direct_target = "target_subdivision_frames" in spec
    if explicit and (spec["subdivision_frames"] is None or "quarter_frames" not in spec
                     or (preview and not (rhythm_check or changes or tap_check))):
        raise ValueError("An explicit source grid requires quarters and a subdivision review")
    if direct_target and (spec["target_subdivision_frames"] is None
                          or "target_quarter_frames" not in spec or preview):
        raise ValueError("An explicit destination grid requires a complete target clock")
    ticks = subdivision_guides(q, subdivision_frames=spec.get("subdivision_frames"))
    clock_detail = {"subdivision_frames": ticks.tolist()} if explicit else {}
    intended = np.asarray(spec.get("target_quarter_frames", q))
    targets = (subdivision_guides(intended, subdivision_frames=spec.get("target_subdivision_frames"))
               if "target_quarter_frames" in spec else ticks)
    if len(targets) != len(ticks):
        raise ValueError("Different number of target and source beats")
    if min(np.diff(np.r_[ticks, q[-1]])) < .060*rate or q[-1]-q[0] > 240*rate:
        raise ValueError("Unsupported source window")
    sha = content_hash(path)
    if sha!=spec["source_sha256"]:
        raise ValueError("Changed audio source")
    def load(file, start, stop, total):
        with sf.SoundFile(file) as f:
            if f.channels!=2 or f.samplerate!=rate or f.frames!=total:
                raise ValueError("Different channel count, rate or timeline")
            f.seek(int(start))
            x = f.read(int(stop-start),dtype="float32",always_2d=True)
            if len(x)!=stop-start or not np.isfinite(x).all():
                raise ValueError("Incomplete or invalid local audio")
            return x
    total = sf.info(path).frames
    if q[-1] > total:
        raise ValueError("Right boundary beyond recording")
    if samples is not None:
        from superdj.pulse_sample_search import inspect_samples
        margin = round(.42*rate)
        left = max(0, int(ticks[0])-margin)
        right = min(total, int(ticks[-1])+margin)
        clock_detail["sample_search"] = inspect_samples(
            load(path, left, right, total), ticks-left, rate, origin=left,
            examine=samples.get("slots"), verify=samples.get("verify", True))
        if content_hash(path) != sha:
            raise ValueError("Source changed during sample search")
    if local_check:
        from superdj.pulse_rises import local_rises
        # Include all donor positions relative to the widest search.
        detailed = inspect_attacks and verify_rises
        margin = round((.46 if detailed else .35 if verify_rises else .20)*rate)
        left = max(0, int(ticks[0])-margin)
        right = min(total, int(ticks[-1])+margin)
        stereo_rises = load(path, left, right, total)
        clock_detail["local_rises"] = local_rises(
            stereo_rises, ticks-left, rate, origin=left, verify=verify_rises)
        if detailed:
            from superdj.attack_rises import audit_rises
            clock_detail["rise_audit"] = audit_rises(
                stereo_rises, ticks-left, rate, clock_detail["local_rises"], origin=left)
        del stereo_rises
        if content_hash(path) != sha:
            raise ValueError("Source changed during local rise search")
    if spacing_check:
        from superdj.pulse_spacing import repeated_spacing
        # The derivative at the first time also needs its left neighbour.
        margin = round(.110*rate)+round(.095*rate)+1
        left = max(0, int(q[0])-margin)
        right = min(total, int(q[-2])+margin)
        stereo_spacing = load(path, left, right, total)
        clock_detail["repeated_spacing"] = repeated_spacing(
            stereo_spacing, ticks[::4]-left, rate, beats_per_bar=meter)
        if inspect_attacks:
            from superdj.attack_intervals import interval_review
            from superdj.attack_recurrence import repeated_phase
            clock_detail["interval_review"] = interval_review(
                stereo_spacing, ticks[::4]-left, rate, beats_per_bar=meter)
            clock_detail["recurring_phase"] = repeated_phase(
                stereo_spacing, ticks[::4]-left, rate, beats_per_bar=meter, verify=True)
        del stereo_spacing
        if content_hash(path) != sha:
            raise ValueError("Source changed during spacing search")
    if texture is not None:
        from superdj.pulse_texture import recurring_texture
        from superdj.pulse_drift import texture_drift
        source = load(path, 0, total, total)
        clock_detail["texture_reference"] = recurring_texture(
            source, ticks, texture["quarter_frames"], rate, beats_per_bar=meter,
            exclude=texture.get("exclude", ()), component=texture.get("component", "side"),
            step=texture.get("step", 5), verify=texture.get("verify", False))
        clock_detail["texture_reference"]["drift"] = texture_drift(
            clock_detail["texture_reference"]["cells"], rate, beats_per_bar=meter)
        if phase_check:
            from superdj.pulse_phase_review import compare_phases
            primary = texture.get("component", "side")
            second = {"mid": "side", "side": "mid", "left": "right", "right": "left"}[primary]
            other = recurring_texture(
                source, ticks, texture["quarter_frames"], rate, beats_per_bar=meter,
                exclude=texture.get("exclude", ()), component=second, step=texture.get("step", 5), verify=texture.get("verify", False))
            pair = {primary: clock_detail["texture_reference"]["cells"], second: other["cells"]}
            comparison = compare_phases(
                ticks, pair, clock_detail["repeated_spacing"]["links"], rate, beats_per_bar=meter)
            comparison["other_texture"] = other
            clock_detail["phase_review"] = comparison
        del source
        if content_hash(path) != sha:
            raise ValueError("Source changed during texture search")
    if tap_check:
        # Keep the original margins and hashes for all existing checks.
        from superdj.pulse_bass_tap import bass_taps
        begin = max(0, int(q[0])-round(.5*rate))
        end = min(total, int(q[-1])+round(.5*rate))
        clock_detail["bass_taps"] = bass_taps(
            load(path, begin, end, total), ticks-begin, rate,
            beats_per_bar=meter, origin=begin, inspect_bass=True)
        if "texture_reference" in clock_detail:
            from superdj.pulse_companions import companion_offsets
            clock_detail["companion_offsets"] = companion_offsets(
                clock_detail["bass_taps"]["bass_phase"],
                clock_detail["texture_reference"]["cells"], rate, beats_per_bar=meter)
    if preview:
        from superdj.pulse_preview import preview_coverage
        first = max(0, int(q[0])-round(.2*rate))
        stop = min(total, int(q[-1])+round(.2*rate))
        from superdj.pulse_accents import accent_profile
        excerpt = load(path, first, stop, total)
        local = q.astype(np.int64)-first
        hint = preview_coverage(excerpt, rate, local/rate)
        if _bass is not None:
            from superdj.pulse_bass_preview import bass_profile
            _bass.append(bass_profile(excerpt, rate, local))
        if _patches is not None:
            from superdj.pulse_blend_preview import fingerprint_excerpt
            _patches.append(fingerprint_excerpt(excerpt, rate, local/rate, with_bass=True))
        accents = (accent_profile(excerpt, rate, local, beats_per_bar=meter)
                   if np.max(np.diff(local)) <= 2*rate else
                   dict(advisory_only=True, scope="unsupported long interval", cells=[]))
        detail = {}
        if changes:
            from superdj.pulse_motif import repeated_changes
            detail["repeated_changes"] = repeated_changes(
                excerpt, ticks-first, rate, beats_per_bar=meter, origin=first,
                inspect_borders=borders)
        if rhythm_check:
            from superdj.pulse_periods import rhythmic_intervals
            detail["rhythmic_intervals"] = rhythmic_intervals(
                excerpt, rate, local, beats_per_bar=meter, origin_frame=first,
                stereo_intervals=stereo_intervals,
                subdivision_frames=ticks-first if explicit else None)
        return dict(schema="native-coverage-preview-v1", source_sha256=sha, role=role,
                    beats_per_bar=meter, rate=rate, quarter_frames=q.tolist(), **clock_detail,
                    advisory_only=True, coverage=hint, accents=accents,
                    metrics=dict(priority=hint["priority"], reasons=hint["reasons"]), **detail)
    if stem is not None:
        if Path(stem).resolve()==path.resolve() or content_hash(stem)!=spec["drums_sha256"]:
            raise ValueError("Invalid or changed drum layer")
        windows = [(max(0,int(q[0])-rate), min(total,int(q[-1])+rate))]
    elif separate is not None:
        if rate!=48000:
            raise ValueError("The configured local separator expects a 48 kHz stereo source")
        windows = (list(analysis_windows(ticks,rate,total)) if q[0]>=minimum_preroll(rate)
                   else [(0,min(total,int(q[-1])+rate*2))])
    else:
        raise ValueError("Provide a drum layer or use the configured local separator")
    passes = []
    secondary = []
    instruments = {}
    proposal = None
    sensitivity = None
    texture = None
    front_pass = None
    corroborated_repeats = None
    relative_timing = dict(status="insufficient_contexts", cells=[]) if relative else None
    sharp_timing = None
    for start,stop in windows:
        t0=time.perf_counter()
        x = load(path,start,stop,total)
        t1=time.perf_counter()
        if stereo and front_pass is None:
            from superdj.pulse_spatial import source_fronts
            front_pass = source_fronts(x, ticks-start, rate)
            front_seconds = time.perf_counter()-t1
        if changes and not passes:
            from superdj.pulse_motif import repeated_changes
            clock_detail["repeated_changes"] = repeated_changes(
                x, ticks-start, rate, beats_per_bar=meter, origin=start,
                inspect_borders=borders)
        if sharp and sharp_timing is None:
            from superdj.pulse_clicks import inspect_sharp
            sharp_timing = inspect_sharp(x, ticks-start, rate, origin=start, beats_per_bar=meter)
        layer_start = time.perf_counter()
        branches = {}
        if extra:
            parts = separate(x, devices, views=("drums","bass","other"))
            y = parts["drums"]
            branches = {name:parts[name] for name in ("bass","other")}
            del parts
        else:
            y = load(stem,start,stop,total) if stem else separate(x,devices)
        t2=time.perf_counter()
        rows = analyze_percussion(x,y,ticks-start,rate,beats_per_bar=meter)
        if inspect_attacks:
            from superdj.attack_review import inspect_crop
            from superdj.attack_witness import inspect_layers
            if not passes:
                from superdj.attack_echo import first_crop
                clock_detail["fading_repeats"] = first_crop(x, ticks-start, rows, rate, start)
            instrument_crops.append(inspect_layers(x, y, ticks-start, rows, rate, origin=start))
            attack_crops.append(inspect_crop(x, y, ticks-start, rows, rate, origin=start,
                                              beats_per_bar=meter))
        from superdj.pulse_family import trace_bass_families
        repeats = trace_bass_families(x, y, rows, rate, beats_per_bar=meter)
        repeats["window_start_frame"] = start
        if branches:
            from superdj.pulse_instruments import measure_accompaniment
            notes_by_layer = measure_accompaniment(x, branches["bass"], branches["other"],
                                                    ticks-start, rate, beats_per_bar=meter)
            for name, layer in branches.items():
                notes = notes_by_layer[name]
                instruments.setdefault(name,[]).append(dict(
                    start=start,stop=stop,rows=notes,estimate_sha256=_digest(layer)))
            del layer, branches
        t3=time.perf_counter()
        if probe and not passes:
            from superdj.pulse_stability import phase_probe
            sensitivity = phase_probe(x, y, ticks-start, rate, rows, beats_per_bar=meter)
            sensitivity["window_start_frame"] = start
            from superdj.pulse_cycle import texture_phase
            interest = [i for i, row in enumerate(rows[::4])
                        if row.get("frame") is None or row.get("clipped")]
            texture = texture_phase(x, ticks[::4]-start, rate,
                                    beats_per_bar=meter, examine=interest)
            texture["window_start_frame"] = start
        t4=time.perf_counter()
        if not passes and any(not r.get("event") for r in rows[::4]):
            proposal = compare_search(x,y,q-start,rate,rows,role=role,beats_per_bar=meter,
                                      origin_frame=start)
            if proposal:
                proposal["window_start_frame"] = start
        # A competing onset is a review point only. Do not mix it into
        # the primary detector's pass count or into the consensus vote.
        for row in rows:
            for evidence in row.get("secondary_onsets", ()):
                i = row["slot"]
                at = int(evidence["frame"])+start
                secondary.append(dict(context=len(passes), slot=i, bar=1+i//(4*meter),
                                      beat=1+i//4%meter, subdivision=i%4, frame=at,
                                      offset_us=(at-int(ticks[i]))*1.e6/rate,
                                      method=evidence["source_method"]))
        passes.append(dict(start=start, stop=stop, rows=rows, metrics=_metrics(rows),
                           repeated_bass=repeats,
                           source_pcm_sha256=_digest(x), drums_pcm_sha256=_digest(y),
                           seconds=dict(decode=t1-t0,layer=t2-layer_start,detection=t3-t2,
                                        phase_probe=t4-t3,clock_review=time.perf_counter()-t4)))
        if inspect_attacks and probe and len(windows) == 5 and len(passes) == 1:
            from superdj.onset_windows import layer_checks
            clock_detail["attack_support"] = layer_checks(x, y, passes[0], rate)
        if len(passes) == len(windows) and len(passes) >= 5:
            from superdj.pulse_peer import inspect_recurrences
            corroborated_repeats = inspect_recurrences(
                x, passes, rate, origin=start, beats_per_bar=meter)
            if relative:
                from superdj.pulse_relative import inspect_relative
                relative_timing = inspect_relative(
                    x, passes, rate, origin=start, beats_per_bar=meter)
        del x,y
    stable = None
    if len(passes)>=3:
        stable = context_consensus(passes,rate,beats_per_bar=meter)
    if content_hash(path)!=sha or (stem and content_hash(stem)!=spec["drums_sha256"]):
        raise ValueError("Audio changed during measurement")
    # Absolute source frames for readers. Keep each input pass local and
    # record its origin for repeatable correlation on the exact PCM.
    points = []
    for r in stable if stable is not None else passes[0]["rows"]:
        slot = r["slot"]
        target = int(ticks[slot])
        frame = None if r.get("clipped") else r.get("frame")
        if frame is not None:
            frame = int(frame)+(passes[0]["start"] if stable is None else 0)
        points.append(dict(slot=slot, bar=1+slot//(meter*4), beat=1+(slot//4)%meter,
                           subdivision=slot%4, guide=target, frame=frame,
                           offset_us=None if frame is None else (frame-target)*1.e6/rate,
                           reason=r["reason"], votes=r.get("votes")))
    if inspect_attacks:
        from superdj.attack_review import compare_crops
        from superdj.attack_witness import compare_layers
        clock_detail["layer_audit"] = compare_layers(instrument_crops, points, rate)
        clock_detail["attack_review"] = compare_crops(
            attack_crops, points, rate, beats_per_bar=meter)
        from superdj.onset_clock import inspect_controls
        clock_detail["control_preview"] = inspect_controls(
            [*ticks, q[-1]], [*targets, intended[-1]], passes, attack_crops, points, rate)
    source_check = None
    if front_pass is not None:
        from superdj.pulse_spatial import compare_fronts
        source_check = compare_fronts(front_pass, points, passes[0]["start"], rate)
        source_check.update(local_evidence=front_pass, elapsed_seconds=front_seconds)
    auxiliary = {}
    for name, windows in instruments.items():
        consensus = (context_consensus(windows,rate,beats_per_bar=meter)
                     if len(windows)>=3 else None)
        auxiliary[name] = dict(contexts=windows,consensus=consensus,
                               scope="instrumental changes only, excluded from drum coverage")
    rhythm = None
    if auxiliary:
        from superdj.pulse_instruments import rhythm_evidence
        hits = stable if stable is not None else passes[0]["rows"]
        layers = {k: (v["consensus"] if stable is not None else v["contexts"][0]["rows"])
                  for k, v in auxiliary.items()}
        combined = rhythm_evidence(hits, layers, rate)
        if stable is None:
            for u in combined:
                u["guide"] += passes[0]["start"]
                if u["frame"] is not None:
                    u["frame"] += passes[0]["start"]
                u["evidence"] = {k: f+passes[0]["start"] for k, f in u["evidence"].items()}
        rhythm = dict(points=combined, evidence_per_division={
            kind: [sum(u["kind"] == kind for u in combined[j::4]) for j in range(4)]
            for kind in ("drums", "bass", "other", "competing_instruments", "unconfirmed")},
            scope="source observations, accompaniment is never counted as verified drums")
    from superdj.review_stretch import check_observed_spacing
    spacing = check_observed_spacing(
        points, targets, rate, read_interval=lambda first, end: load(path, first, end, total))
    spacing["clock"] = "target" if "target_quarter_frames" in spec else "source_grid"
    spacing["quarter_frames"] = intended.tolist()
    if direct_target or (explicit and "target_quarter_frames" not in spec):
        spacing["subdivision_frames"] = targets.tolist()
    bar_test = None
    if by_bars:
        from superdj.pulse_bar_clock import context_bar_clock
        model = spec["model"]
        try:
            alternative = context_bar_clock(model["beats"], model["downbeats"], q, rate,
                                            role=role, beats_per_bar=meter)
        except ValueError as exc:
            bar_test = dict(status="unavailable", reason=str(exc))
        else:
            trial = alternative["quarter_frames"]
            if trial[-1] > total or trial[-1]-trial[0] > 240*rate:
                bar_test = dict(status="outside_recording_or_window", proposal=alternative)
            elif trial == q.tolist():
                bar_test = dict(status="same_clock", proposal=alternative)
            else:
                # Measure in a fresh crop, even if the proposed endpoint
                # lies beyond the first crop. Never pool different clocks.
                trial_spec = dict(spec, quarter_frames=trial, compare_bar_clock=False)
                trial_spec.pop("subdivision_frames", None)
                other = review(trial_spec, devices=devices, separate=separate)
                bar_test = dict(status="measured_separately", proposal=alternative, review=other)
    from superdj.pulse_precision import precision_report
    precision = precision_report(passes, sensitivity, rate, beats_per_bar=meter)
    from superdj.pulse_candidates import inspect_candidates, inspection_cues
    candidates = inspect_candidates(passes, sensitivity, rate, beats_per_bar=meter)
    return dict(schema="native-pulse-review-v1",source_sha256=sha,rate=rate,
                beats_per_bar=meter, role=role, quarter_frames=q.tolist(), **clock_detail,
                metrics=_metrics(points), points=points, contexts=passes, spacing=spacing,
                source_fronts=source_check, corroborated_repeats=corroborated_repeats,
                relative_timing=relative_timing, sharp_timing=sharp_timing,
                secondary_onsets=secondary, repeated_candidates=candidates,
                inspection_cues=inspection_cues(passes, precision, candidates),
                instrumental_views=auxiliary, rhythm=rhythm, phase_probe=sensitivity,
                texture_phase=texture, repeatability=precision,
                consensus=stable, alternative=proposal, model_search=search, bar_comparison=bar_test,
                scope="observation only, no inferred attacks or mix approval")


def _recheck_source(reports, path):
    import soundfile as sf
    from superdj.history import content_hash
    from superdj.onset_windows import cross_check
    from superdj.attack_consistency import measure
    from superdj.pulse_consensus import _integer
    from superdj.pulse_recheck import remeasure, probe_radius

    if not isinstance(reports, (list, tuple)) or not 2 <= len(reports) <= 64:
        raise ValueError("Supply two or more completed reviews")
    source_hash = reports[0]["source_sha256"]
    rate = _integer(reports[0]["rate"])
    reach = probe_radius(rate)
    if content_hash(path) != source_hash:
        raise ValueError("Expected the original stereo file")
    with sf.SoundFile(path) as f:
        if f.channels != 2 or f.samplerate != rate:
            raise ValueError("Changed source format")
        checked = {}
        for record in reports:
            if (record["source_sha256"] != source_hash or _integer(record["rate"]) != rate
                    or len(record["contexts"]) != 5):
                raise ValueError("Expected five contexts on the same native source")
            for c in record["contexts"]:
                key = (_integer(c["start"]), _integer(c["stop"]))
                lo, hi = key
                if not 0 <= lo < hi <= f.frames:
                    raise ValueError("Invalid source interval")
                if key not in checked:
                    f.seek(lo)
                    digest = hashlib.sha256()
                    for first in range(lo, hi, 96000):
                        n = min(96000, hi-first)
                        buf = f.read(n, dtype="float32", always_2d=True)
                        if len(buf) != n:
                            raise ValueError("Truncated stereo excerpt")
                        digest.update(buf.astype("<f4", copy=False).tobytes())
                    checked[key] = digest.hexdigest()
                if c.get("source_pcm_sha256") != checked[key]:
                    raise ValueError("A review used a different stereo excerpt")

        def probe(guide):
            if not 0 <= guide < f.frames:
                raise ValueError("Guide is outside the recording")
            start = max(0, guide-reach)
            f.seek(start)
            x = f.read(min(f.frames, guide+reach)-start, dtype="float32", always_2d=True)
            return remeasure(x, guide, rate, origin=start)

        def translated(guide):
            pad = reach + round(.017*rate)
            lo, hi = max(0, guide-pad), min(f.frames, guide+pad)
            f.seek(lo)
            samples = f.read(hi-lo, dtype="float32", always_2d=True)
            if len(samples) != hi-lo:
                raise ValueError("Truncated stereo excerpt")
            return measure(samples, guide, rate, origin=lo)

        comparison = cross_check(reports, recheck=probe, probe=translated)
    if content_hash(path) != source_hash:
        raise ValueError("Recording changed during comparison")
    return comparison


def review_request(spec, *, devices=()):
    """Evaluate one review or two distinct reviews on an explicit target clock."""
    if "compare_windows" in spec:
        if set(spec) == {"compare_windows", "recheck_source"}:
            return _recheck_source(spec["compare_windows"], Path(spec["recheck_source"]))
        if set(spec) != {"compare_windows"}:
            raise ValueError("Compare only completed reviews")
        from superdj.pulse_consistency import compare_windows
        return compare_windows(spec["compare_windows"])

    def measure(side):
        separate = None
        if not side.get("drums") and not side.get("coverage_only"):
            from tools.review_local_separator import isolate_for_review, isolate_views
            separate = isolate_views if side.get("instrumental_views") else isolate_for_review
        return review(side, devices=devices, separate=separate)

    if not {"outgoing", "incoming"}.intersection(spec):
        return measure(spec)
    from superdj.pulse_clock import subdivision_guides
    from superdj.pulse_screen import screen_pair

    search = "section_search" in spec
    expected = {"outgoing", "incoming", "target_quarter_frames"}
    preview = spec.get("coverage_only", False)
    if type(preview) is not bool or (search and preview):
        raise ValueError("Invalid pair preview")
    if "coverage_only" in spec:
        expected.add("coverage_only")
    if search:
        expected.add("section_search")
    bass = spec.get("bass_preview")
    if "bass_preview" in spec:
        if (not preview or not isinstance(bass, dict)
                or set(bass)-{"style", "level_db", "handoff", "compare_handoffs"}):
            raise ValueError("Bass preview requires a pair in coverage-only mode")
        expected.add("bass_preview")
    details = {}
    if "target_subdivision_frames" in spec:
        if preview or spec["target_subdivision_frames"] is None:
            raise ValueError("An explicit destination grid requires a full pair review")
        expected.add("target_subdivision_frames")
        details["target_subdivision_frames"] = spec["target_subdivision_frames"]
    if set(spec) != expected:
        raise ValueError("Pair review requires two sources and a shared target clock")
    target = spec["target_quarter_frames"]
    subdivision_guides(target, subdivision_frames=details.get("target_subdivision_frames"))
    left, right = spec["outgoing"], spec["incoming"]
    if (left["role"] != "tail" or right["role"] != "head" or left["rate"] != right["rate"]
            or left["source_sha256"] == right["source_sha256"]
            or any({"target_quarter_frames", "target_subdivision_frames", "coverage_only"}.intersection(s)
                   for s in (left, right))):
        raise ValueError("Expected distinct tail and head at one rate and one shared clock")
    if preview:
        from superdj.pulse_blend_preview import compare_excerpts
        patches = []
        energy = [] if bass is not None else None
        outgoing, incoming = (review(dict(side, coverage_only=True, target_quarter_frames=target),
                                     devices=devices, _patches=patches, _bass=energy)
                              for side in (left, right))
        detail = {}
        if energy is not None:
            from superdj.pulse_bass_preview import bass_preview
            params = dict(bass)
            compare = params.pop("compare_handoffs", False)
            if type(compare) is not bool or compare and left["beats_per_bar"] != right["beats_per_bar"]:
                raise ValueError("Compare handoffs only in one shared meter")
            if compare:
                params["compare_meter"] = left["beats_per_bar"]
            detail["bass_preview"] = bass_preview(*energy, left["rate"], target, **params)
        from superdj.attack_competition import inspection_priority
        competition = compare_excerpts(*patches)
        queue = inspection_priority(
            [outgoing["coverage"], incoming["coverage"]], competition,
            competition["paired_bass"]["stress"],
            bass_gap=bool(detail.get("bass_preview", {}).get("check")))
        return dict(schema="native-coverage-pair-v1", advisory_only=True, **detail,
                    competition=competition, inspection_priority=queue,
                    outgoing=outgoing, incoming=incoming,
                    metrics=dict(tail=outgoing["metrics"], head=incoming["metrics"]))
    if search:
        from superdj.pulse_sections import pair_sections
        options = spec["section_search"]
        if (not isinstance(options, dict) or "first_downbeats" not in options
                or set(options)-{"first_downbeats", "all_subdivisions"}
                or any(s.get("drums") or not s.get("phase_probe", True) for s in (left, right))):
            raise ValueError("Section search requires independent contexts, shifted probes and downbeat phases")
        outgoing = measure(dict(left, phase_probe=True))
        incoming = measure(dict(right, phase_probe=True))
        result = pair_sections(outgoing, incoming, target, **options, **details)
        metrics = {k:result[k] for k in ("status", "quarter_count", "required_per_deck", "first_quarters")}
        return dict(schema="native-section-review-v1", outgoing=outgoing, incoming=incoming,
                    metrics=metrics, sections=result, advisory_only=True)
    outgoing = measure(dict(left, target_quarter_frames=target, **details))
    incoming = measure(dict(right, target_quarter_frames=target, **details))
    pair = screen_pair(outgoing, incoming, target, **details)
    if "control_preview" in outgoing and "control_preview" in incoming:
        from superdj.onset_pair import inspect_pair
        pair["control_timing"] = inspect_pair(outgoing, incoming, target, **details)
    metrics = {k:pair[k] for k in ("paired", "slots", "max_gap_us", "above_250us", "check_slots")}
    return dict(schema="native-pair-review-v1", outgoing=outgoing, incoming=incoming,
                metrics=metrics, forecast=pair, advisory_only=True)


def main():
    from superdj.storage_budget import WorkBudget,validate_storage_path,workstation_policy

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request",type=Path)
    parser.add_argument("report",type=Path)
    args=parser.parse_args()
    cfg=workstation_policy()
    validate_storage_path(args.report)
    if args.report.exists() or not args.report.parent.is_dir():
        parser.error("Select a new report in an existing working directory")
    budget=WorkBudget(int(cfg["storage_max_gb"]*1.e9),[Path(cfg["storage_root"])])
    spec=json.loads(args.request.read_text(encoding="utf-8-sig"))
    with limit_scope(native=True):
        report=review_request(spec, devices=cfg.get("gpu_devices", ()))
        data=json.dumps(report,default=_native,ensure_ascii=False,allow_nan=False).encode()
        budget.check(len(data))
        validate_storage_path(args.report)
        with args.report.open("xb") as f:
            f.write(data)
        if args.report.read_bytes()!=data:
            raise OSError("Review failed readback")
        print(json.dumps(report["metrics"]))


if __name__ == "__main__":
    main()
