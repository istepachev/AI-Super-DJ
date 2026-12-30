"""Local command-line workflow, with private inputs and explicit backends."""
from __future__ import annotations
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import random

from .storage import private_path, read_json, select_tracks, write_json


def _records(path):
    value = read_json(path)
    return value.get("records", value.get("tracks")) if isinstance(value, dict) else value


def _playlist(args):
    if getattr(args, '_programme_playlist', None) is not None:
        return args._programme_playlist
    if args.playlist:
        return read_json(args.playlist)
    from .storage_budget import validate_storage_path
    validate_storage_path(args.work)
    seed = args.seed if args.seed is not None else random.SystemRandom().randrange(2**32)
    playlist = select_tracks(args.folder, args.count if args.count is not None else 15, seed,allow_repeats=getattr(args,'allow_repeats',False))
    write_json(Path(args.work) / "playlist.json", playlist)
    return playlist


def analyze(args, on_analyzed=None):
    from .analysis import analyze_track
    playlist = _playlist(args)
    overrides = read_json(args.grid_json) if args.grid_json else {}
    from .execution import current
    def one(index_track):
        index, track = index_track
        print(f"Analyzing {index}/{len(playlist['tracks'])}: {Path(track['path']).name}", flush=True)
        result = analyze_track(track["path"], track_id=track["id"], ffmpeg=args.ffmpeg,
            backend=args.backend, cache_dir=getattr(args, '_analysis_checkpoint', args.cache),
            checkpoint=args.checkpoint, device=args.device,
            grid=overrides.get(track["id"]), allow_model_download=args.download_model,
            **({'rolling_stems': True} if getattr(args, 'rolling_storage', False) else {}))
        if track.get('playback_intent') is not None:
            from .playtime_policy import playback_intent
            result['playback_intent'] = playback_intent(track)
        if track.get("protected_ranges"):
            import math
            ranges = track["protected_ranges"]
            if not isinstance(ranges, list) or any(not isinstance(r, list) or len(r) != 2 or
                any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in r) or
                not 0 <= r[0] < r[1] <= result["duration"] for r in ranges):
                raise ValueError("Protected ranges must be valid [start,end] source seconds")
            result["protected_ranges"] = ranges
        if on_analyzed:
            on_analyzed(result)
        return result
    values = list(enumerate(playlist['tracks'], 1))
    records = current().map(one, values) if current() else list(map(one, values))
    write_json(Path(args.work) / "records.json", records)
    return records


def plan(args, records=None, *, route=None, section_ranges=None):
    from .planner import plan_tracks
    from .cues import runtime_config
    from .defaults import planning_defaults,playback_defaults
    runtime = runtime_config()
    preferences = planning_defaults(style=getattr(args, 'style', None),
        harmonic_mode=getattr(args, 'harmonic_mode', None),
        energy_arc=getattr(args, 'energy_arc', None), runtime=runtime)
    playback = playback_defaults(long_play=getattr(args,'long_play',False),
        target_play_seconds=getattr(args,'track_play_seconds',None))
    records = records if records is not None else _records(args.records)
    order = read_json(args.fixed_order) if args.fixed_order else None
    route = route or {}
    result = plan_tracks(records, mode=route.get('mode',args.mode), fixed_order=route.get('fixed_order',order),
                         first_id=route.get('first_id',args.first), last_id=route.get('last_id',args.last),
                         seed=route.get('seed',args.seed or 0), energy_arc=preferences['energy_arc'],
                         harmonic_mode=preferences['harmonic_mode'], max_tempo_change=args.max_tempo_change,
                         tempo_ramp_max_change=route.get('tempo_ramp_max_change',args.tempo_ramp_max_change),
                         allow_tempo_reset=route.get('allow_tempo_reset',not args.no_tempo_reset),
                         **({'required_edges':route.get('required_edges',()),'forbidden_edges':route.get('forbidden_edges',())} if route else {}))
    if args.transition_overrides:
        import math
        overrides = read_json(args.transition_overrides)
        if not isinstance(overrides, list):
            raise ValueError("Transition overrides must be a JSON array")
        edges = {(edge["from"], edge["to"]): edge for edge in result["edges"]}
        seen = set()
        for item in overrides:
            if not isinstance(item, dict) or set(item) - {"from", "to", "cue_locks", "overlap_bars", "overlap_beats", "transition_policy"}:
                raise ValueError("Transition override supports only from, to, cue_locks, overlap_bars, overlap_beats and transition_policy")
            pair = (item.get("from"), item.get("to"))
            if pair not in edges or pair in seen:
                raise ValueError("Transition override must identify one unique existing adjacent pair")
            locks = item.get("cue_locks", {})
            bars = item.get("overlap_bars")
            beats = item.get("overlap_beats")
            policy = item.get("transition_policy")
            if not isinstance(locks, dict) or (not locks and bars is None and beats is None and policy is None) or set(locks) - {"incoming_start_seconds", "outgoing_end_seconds"}:
                raise ValueError("Use explicit incoming-start and/or outgoing-end source seconds")
            for value in locks.values():
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                    raise ValueError("Locked source seconds must be nonnegative finite numbers")
            if locks:
                edges[pair]["cue_locks"] = dict(locks)
            if bars is not None:
                if isinstance(bars, bool) or not isinstance(bars, int) or bars not in {2, 4, 8, 16, 32, 40, 44}:
                    raise ValueError("overlap_bars must be 2, 4, 8, 16, 32, 40 or 44")
                edges[pair]["overlap_bars"] = bars
            if beats is not None:
                if bars is not None or isinstance(beats, bool) or not isinstance(beats, int) or not 8 <= beats <= 256 or len(locks) != 2:
                    raise ValueError("overlap_beats requires 8–256 integer beats, both cue locks and no overlap_bars")
                edges[pair]["overlap_beats"] = beats
            if policy is not None:
                if policy not in {"auto", "sync", "review"}:
                    raise ValueError("transition_policy must be auto, sync or review")
                edges[pair]["transition_policy"] = policy
            seen.add(pair)
    # The target is time between actual CUE starts. Outgoing overlap continues
    # into the next chapter; the separate full-deck cap still includes it.
    result['style'] = preferences['style']
    result['workflow_preferences'] = preferences
    result['mixing_preferences'] = dict(preferred_overlap_bars=32,
        **playback,
        curve_profile_status=('configured DJ Zhilin reference; validated during mixing'
            if runtime.get('zhilin_profile') else 'packaged approved DJ Zhilin reference; validated during mixing')
            if preferences['style'] == 'zhilin' else 'ordinary SYNC band curves')
    from .compact import arrange_sync,CompactRouteRefusal
    if route.get('anchor_plan') and section_ranges is None:
        from .programme import retained_geometry
        section_ranges=retained_geometry(result,route)
    if all(row.get('downbeats') and row.get('duration', row.get('duration_seconds')) for row in records):
        try:
            result = arrange_sync(result, records, zhilin=preferences['style'] == 'zhilin', ffmpeg=getattr(args, 'ffmpeg', None),
                **({'prefer_native_fronts': True} if getattr(args, 'rolling_storage', False) else {}),
                **({'minimum_play_seconds': args._programme_chapter_floor}
                   if route and hasattr(args, '_programme_chapter_floor') else {}),
                **({'section_ranges': section_ranges} if section_ranges is not None else {}),
                **({'sample_rate':args.sample_rate} if route and getattr(args,'sample_rate',None) else {}),
                **{k:playback[k] for k in ['target_play_seconds','maximum_play_seconds','allow_long_play']})
        except CompactRouteRefusal as error:
            error.proposed_order=tuple(result['order']);raise
    else:
        result['section_warnings'] = ['Order-only plan: audio analysis/grid required before compact SYNC rendering']
    if result.get('sections'):
        from .playtime_policy import audit_playtime
        # Programme metadata proposals still pass the same stock gate before
        # rendering; keep their rejected prediction for the outer pacing search.
        result['playtime_audit'] = audit_playtime(result,records,require=not bool(route))
    # The automatic programme writes its full approved route immediately
    # before audio preparation. Rejected proposals retain the compact
    # ordered chapter audit and physical identity in the recovery journal.
    if not getattr(args, "_defer_programme_plan_write", False):
        write_json(Path(args.work) / "plan.json", result)
    sync_count = sum(edge.get('transition_policy') == 'sync' for edge in result['edges'])
    print(f"Planned {len(result['order'])} tracks; {sync_count} shared-phase SYNC transitions; {result['method']}", flush=True)
    return result


def render(args, records=None, planned=None, prepared_data=None):
    from .adapters import master_set, prepare_tracks
    from .quality import export_audio, measure_audio
    from .execution import phase
    from .render import render_plan, validate_transition_policy
    work = private_path(args.work)
    directory = private_path(args.output)
    from .storage_budget import validate_storage_path
    validate_storage_path(work)
    validate_storage_path(directory)
    work.mkdir(parents=True, exist_ok=True)
    from .execution import current
    if current(): current().watch_work(work)
    directory.mkdir(parents=True, exist_ok=True)
    if not args.name or Path(args.name).name != args.name or any(c in args.name for c in '/\\:'):
        raise ValueError("Use a simple output filename stem")
    if not args.overwrite and any((directory / f"{args.name}.{ext}").exists() for ext in ("flac", "mp3")):
        raise FileExistsError("Output already exists; use a new name or --overwrite")
    records = records if records is not None else _records(args.records)
    planned = planned if planned is not None else read_json(args.plan)
    rolling_storage = getattr(args, 'rolling_storage', False)
    if rolling_storage and not args.no_mp3:
        raise ValueError('Rolling storage requires FLAC-only delivery')
    compression = {'replay_pcm': True, 'compressed_pcm': True} if rolling_storage else {}
    from .minimum_timeline import native_records, native_plan, native_prepared
    records, planned = native_records(records), native_plan(planned)
    if getattr(args, 'review_attacks', False):
        records = [dict(t, review_attacks=True) for t in records]
    validate_transition_policy(planned, allow_hard_cut=args.allow_hard_cut,
                               allow_unverified=args.allow_unverified,
                               tempo_conflict_policy=args.tempo_conflict_policy)
    if planned.get('sections'):
        from .resources import admit_master
        from .sync import shared_clock
        by_id = {row['id']:row for row in records}
        expected = sum(s.get('predicted_play_seconds',0) for s in planned['sections'].values())
        for edge in planned['edges']:
            beats = edge.get('overlap_beats') or edge.get('overlap_bars',32)*4
            expected -= shared_clock(by_id[edge['from']]['bpm'],by_id[edge['to']]['bpm'],beats,args.sample_rate)['duration_seconds']
        if expected>0:
            if rolling_storage or planned.get('programme_request'):
                # The actual mastering admission runs after the verified
                # premix and retirement of its reproducible deck artifacts.
                admit_master(round(expected*args.sample_rate),args.sample_rate,check_storage=False, **compression)
            else:
                admit_master(round(expected*args.sample_rate),args.sample_rate, **compression)
    # Preserve previous intermediates when a user deliberately repeats a run.
    if (work / "premix.wav").exists():
        work = work / ("run_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%f"))
        work.mkdir(parents=True, exist_ok=False)
    prepare_on_demand = None
    if rolling_storage:
        from functools import partial
        from .adapters import single_preparation

        profiles = read_json(args.noise_profiles) if args.noise_profiles else None
        supplied = prepared_data or (read_json(args.prepared) if args.prepared else {})
        prepared = {identity: value for identity, value in supplied.items() if value is not None}
        prepare_on_demand = partial(single_preparation, audamcp=args.audamcp, ffmpeg=args.ffmpeg,
                                    ffprobe=args.ffprobe, git=args.git, noise_profiles=profiles,
                                    sample_rate=args.sample_rate)
    elif prepared_data is not None:
        prepared = prepared_data
    elif args.prepared:
        prepared = read_json(args.prepared)
    else:
        profiles = read_json(args.noise_profiles) if args.noise_profiles else None
        prepared = prepare_tracks(records, work, audamcp=args.audamcp, ffmpeg=args.ffmpeg,
                                  git=args.git, noise_profiles=profiles, progress=lambda s: print(s, flush=True),
                                  sample_rate=args.sample_rate)
    prepared = native_prepared(prepared, work / 'native_prepared')
    from .adapters import measure_prepared
    measure_prepared([row for row in records if row['id'] in prepared] if rolling_storage else records,
                     prepared, work, ffmpeg=args.ffmpeg, ffprobe=args.ffprobe)
    write_json(work / 'effective_plan.json', planned)
    write_json(work / 'effective_records.json', records)
    write_json(work / "prepared.json", prepared)
    premix = work / "premix.wav"
    print("Rendering tempo maps and transitions", flush=True)
    with phase('render_wall'):
        from .minimum_timeline import render_with_minimum_recovery
        rendered, planned, records, prepared = render_with_minimum_recovery(planned, records, prepared, premix, work / "render",
                               ffmpeg=args.ffmpeg, rubberband=args.rubberband,
                               sample_rate=args.sample_rate,
                               max_tempo_change=planned.get("constraints", {}).get("max_tempo_change_per_deck", 0.06),
                               max_intro_trim_seconds=args.max_intro_trim_seconds,
                               transition_bars=args.transition_bars, allow_unverified=args.allow_unverified,
                               allow_hard_cut=args.allow_hard_cut,
                               tempo_conflict_policy=args.tempo_conflict_policy,
                               tempo_ramp_max_change=args.tempo_ramp_max_change if args.tempo_ramp_max_change is not None else 0.25,
                               tempo_ramp_seconds=args.tempo_ramp_seconds,
                               native_exit_seconds=args.native_exit_seconds,
                               sync_max_change=args.sync_max_change,
                               sync_transition_bars=args.sync_transition_bars,
                               bridge_overlap_beats=args.bridge_overlap_beats,
                               **({'allow_native_attack_preservation': True}
                                  if getattr(args, 'retain_native_attacks', False) else {}),
                               **({'rolling_storage': True, 'prepare_on_demand': prepare_on_demand}
                                  if rolling_storage else {}),
                               progress=lambda s: print(s, flush=True))
    if rolling_storage:
        prepared.update({clip['id']: clip.pop('rolling_preparation') for clip in rendered['tracks']
                         if 'rolling_preparation' in clip})
    write_json(work / 'effective_plan.json', planned)
    write_json(work / 'effective_records.json', records)
    write_json(work / 'prepared.json', prepared)
    write_json(work / "render.json", rendered)
    if len(rendered["tracks"]) != len(records) or len({t["id"] for t in rendered["tracks"]}) != len(records):
        raise RuntimeError("Render did not preserve every track exactly once")
    if planned.get('programme_request'):
        from .programme import require_actual, assert_new_sources
        require_actual(planned,records,rendered)
        from .cues import runtime_config
        if not runtime_config().get('delivery_root') and planned['programme_request'].get('automatic_selection') and not planned['programme_request'].get('allow_repeats'):
            assert_new_sources(records)
    master_path = work / ("master.flac" if rolling_storage else "master.wav")
    from .resources import admit_master
    from .execution import current
    if planned.get('programme_request') and getattr(args,'_programme_work_root',None):
        # A complete, independently witnessed premix is the only PCM needed by
        # mastering and its rhythm/export checks. Retire this run's reproducible
        # deck files before the actual (unchanged) mastering storage admission.
        from .programme_cleanup import retire_completed_pcm
        retire_completed_pcm(args._programme_work_root,work,rendered,
                             analysis_root=Path(args._analysis_checkpoint) if rolling_storage else None)
    elif rolling_storage and getattr(args, '_analysis_checkpoint', None):
        from .programme_cleanup import retire_rolling_analysis
        retire_rolling_analysis(work, Path(args._analysis_checkpoint), rendered)
    admission = admit_master(rendered['total_frames'],rendered['sample_rate'], **compression)
    if current():
        current().metrics['master_admission'] = admission
    print("Mastering the complete set", flush=True)
    with phase('mastering_wall'):
        mastered = master_set(premix, master_path, work, bitwize=args.bitwize, git=args.git,
                              target_lufs=args.target_lufs, ceiling_db=-1.5, **compression)
    from .finishing import finish_verified
    print("Checking mastered rhythm and exporting verified FLAC/MP3 files", flush=True)
    export_limit = {}
    if rolling_storage:
        proof = mastered.get('provenance', {}).get('bounded_master', {}).get('compressed_private_master')
        if proof:
            export_limit['compressed_master_proof'] = proof
            export_limit['consume_private_master'] = True
    if rolling_storage and current():
        from shutil import disk_usage
        from .storage_budget import StorageLimitError
        budget = current().work_budget
        allowance = min(budget.maximum-budget.check(), disk_usage(directory).free)-8*1024**2
        if allowance <= 0:
            raise StorageLimitError('No admitted extent for the verified final FLAC')
        export_limit['maximum_flac_bytes'] = allowance
    with phase('finalization_wall'):
        mastered['rhythm_preservation'], exported = finish_verified(
            premix, master_path, rendered, directory, args.name, ffmpeg=args.ffmpeg,
            ffprobe=args.ffprobe, mp3=not args.no_mp3, overwrite=args.overwrite, **export_limit)
    if rolling_storage:
        master_path.unlink(missing_ok=True)
    manifest = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
                "selection_and_analysis": records, "plan": planned, "preparation": prepared,
                "render": rendered, "mastering": mastered, "exports": exported,
                "listening_review": "pending human audition; measurements do not certify musical quality"}
    write_json(directory / f"{args.name}_manifest.json", manifest)
    names = {r["id"]: Path(r["path"]).stem for r in records}
    lines = ["AI Super DJ — timed playlist", ""]
    for index, track in enumerate(rendered["tracks"], 1):
        seconds = float(track.get("start_seconds", track.get("start_s", 0)))
        hours, minutes, seconds = int(seconds // 3600), int(seconds % 3600 // 60), int(seconds % 60)
        lines.append(f"{index:02}. {hours:02}:{minutes:02}:{seconds:02}  {names[track['id']]}")
    (directory / f"{args.name}_tracklist.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    from .delivery import make_cue,publish_pair
    from .cues import runtime_config
    from .history import register_manifest,import_cue_folder,write_text_index
    cue=make_cue(manifest)
    ready=runtime_config().get('delivery_root')
    if ready:
        strict_programme = (planned.get('programme_request', {}).get('automatic_selection')
                            and not planned['programme_request'].get('allow_repeats'))
        if strict_programme or getattr(args, '_require_unused_sources', False):
            from .programme import assert_new_sources
            assert_new_sources(records)
        manifest['delivery']=publish_pair(exported['flac']['path'],cue,ready)
        write_json(directory/f'{args.name}_manifest.json',manifest)
    history_result=register_manifest(manifest,manifest_path=directory/f'{args.name}_manifest.json')
    if ready and history_result['registered']:
        import_cue_folder(ready);write_text_index(ready)
    if history_result['registered']:
        print(f"Completed history updated: {history_result['unique_sources']} unique sources",flush=True)
    print(f"Completed: {exported['flac']['path']}", flush=True)
    return manifest


def _audio(parser):
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")


def archive_audit(args):
    """Inspect native metadata and exported chapters without changing the mix."""
    import json
    import subprocess
    from .project_archive import audit_archive
    from .quality import measure_audio
    work = private_path(args.work)
    inputs = [Path(p).expanduser().resolve() for p in (args.project, args.cue, args.audio) if p]
    for name in ("archive_audit.json", "archive_audit.json.partial", "export_qa.log"):
        target = work / name
        if any(target.resolve() == source or
               (target.exists() and source.exists() and target.samefile(source)) for source in inputs):
            raise ValueError("Audit output must not overwrite a project, CUE or audio input")
    duration = None
    measurement = None
    if args.measure and not args.audio:
        raise ValueError("--measure requires --audio")
    if args.audio:
        if args.measure:
            measurement = measure_audio(args.audio, ffmpeg=args.ffmpeg, ffprobe=args.ffprobe,
                                        log=work / "export_qa.log")
            duration = measurement["duration_seconds"]
        else:
            result = subprocess.run([args.ffprobe, "-v", "error", "-select_streams", "a:0",
                                     "-show_streams", "-show_format", "-of", "json", args.audio],
                                    capture_output=True, check=True)
            data = json.loads(result.stdout)
            if not data.get("streams"):
                raise ValueError("Export has no audio stream")
            stream = data["streams"][0]
            duration = float(stream.get("duration") or data["format"]["duration"])
            measurement = {"path": str(Path(args.audio).resolve()), "codec": stream["codec_name"],
                           "sample_rate": int(stream["sample_rate"]), "channels": int(stream["channels"]),
                           "duration_seconds": duration, "full_decode_ok": None,
                           "measurement": "container probe only; no loudness, peaks or full decode check"}
    report = audit_archive(args.project, cue=args.cue, export_duration_s=duration,
                            minimum_track_s=args.min_track_seconds,
                            include_native_state=args.include_native_state)
    report["audio_measurement"] = measurement
    declared_duration = report.get("project_duration_metadata_s")
    if duration is not None and declared_duration is not None and abs(duration - declared_duration) > 2.0:
        report["warnings"].append("Project duration metadata differs from the exported audio; "
                                  "use the export duration for timeline review and investigate the mismatch.")
    report["listening_review"] = "pending; metadata and measurements do not certify audible quality"
    write_json(work / "archive_audit.json", report)
    print(f"AI Super DJ: {report['track_count']} tracks, {report['transition_count']} transitions; "
          f"CUE order matches: {report['cue_order_matches']}. Report: {work / 'archive_audit.json'}", flush=True)
    return report


def _source(parser):
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--playlist", help="Private JSON {tracks:[{id,path}]}")
    group.add_argument("--folder", help="Recursively select random audio files")
    parser.add_argument("--count", type=int, default=None, help="Track count (default 15 for ordinary random folder selection)")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--backend", choices=("beat_this", "librosa"), default="beat_this")
    parser.add_argument("--cache")
    parser.add_argument("--checkpoint", default="final0")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--download-model", action="store_true")
    parser.add_argument('--allow-repeats',action='store_true',help='Explicitly allow previously used sources in automatic folder selection')
    parser.add_argument("--grid-json", help="Explicit imported grid overrides keyed by track id")


def _harmonic_options(parser):
    parser.add_argument("--harmonic-mode", choices=("fuzzy", "mood"), default="fuzzy")
    parser.add_argument("--priority", type=float, default=.5, help="0=BPM, 1=key; our explicit weighting")
    parser.add_argument("--direction", choices=("ascending", "descending", "none"), default="ascending")
    parser.add_argument("--bpm-tolerance", type=float, help="Soft absolute adjacent-BPM tolerance, independent of render stretch caps")


def _harmonic_search_options(parser):
    parser.add_argument("--order-objective", choices=("compatible_first", "weighted"),
                        default="compatible_first", help=argparse.SUPPRESS)
    parser.add_argument("--search-seconds", type=float, default=20., help=argparse.SUPPRESS)


def harmonize(args):
    from .harmonize import harmonize_tracks
    from .harmonize_report import export_order_pack
    records = _records(args.records)
    if getattr(args, 'preset', None):
        # A preset must not inherit the teacher's file-order tie permutation.
        records = sorted(records, key=lambda row: str(row.get('id') or row.get('path')))
    settings = dict(mode=args.harmonic_mode, priority=args.priority,
        direction=args.direction, bpm_tolerance=args.bpm_tolerance, first_id=args.first,
        last_id=args.last, locked_chains=read_json(args.locked_chains) if args.locked_chains else None,
        seed=args.seed)
    if getattr(args, 'ranking_profile', None) or getattr(args, 'preset', None):
        from .harmonize_modes_sequence import sequence_mode_tracks
        if getattr(args, 'preset', None):
            from .preset_routes import sequence_ordering_preset
            result = sequence_ordering_preset(records, args.preset,
                routing_priority=_routing_priority(args), **settings)
        else:
            result = sequence_mode_tracks(records, read_json(args.ranking_profile),
                routing_priority=_routing_priority(args), **settings)
    else:
        if getattr(args, 'routing_priority', None) is not None:
            raise ValueError('--routing-priority requires a mode ranking profile')
        result = harmonize_tracks(records, **settings, beam_width=args.beam_width,
            order_objective=args.order_objective, search_seconds=args.search_seconds)
    if getattr(args, 'preset', None):
        result['ordering_preset'] = args.preset
        result['preset_input_policy'] = 'stable ID sort; explicit endpoint and chain constraints retained'
    exported = export_order_pack(records, result, args.work)
    print(f"Harmonized {len(result['order'])} tracks; report: {exported['report']}", flush=True)
    return result


def harmonize_compare(args):
    from .harmonize_compare import compare_orders, load_order, load_analysis
    from .harmonize import harmonize_tracks, harmonic_relation
    records = _records(args.records)
    our_order = load_order(args.our_order, records)
    other_order = load_order(args.other_order, records)
    other_analysis = load_analysis(args.other_order, records, djs_key_source=args.djs_key_source)
    settings = dict(harmonic_mode=args.harmonic_mode, priority=args.priority,
                    direction=args.direction, bpm_tolerance=args.bpm_tolerance)
    result = compare_orders(records, our_order, other_order, other_analysis=other_analysis, **settings)
    # A second search uses exported DJ metadata only when ALL keys/BPM exist.
    if other_analysis:
        by_id = {str(r.get('id') or r.get('path')): r for r in records}
        dj_rows = [{'id': r['id'], 'path': by_id[r['id']].get('path'), **r} for r in other_analysis]
        if len(dj_rows) == len(records) and all(r.get('bpm') and harmonic_relation(r.get('key_camelot') or r.get('key'), r.get('key_camelot') or r.get('key'))['key_from'] for r in other_analysis):
            rerun = harmonize_tracks(dj_rows, mode=args.harmonic_mode, priority=args.priority,
                direction=args.direction, bpm_tolerance=args.bpm_tolerance, seed=args.seed,
                first_id=args.first, last_id=args.last, order_objective=args.order_objective,
                search_seconds=args.search_seconds)
            result['replanned_on_other_metadata'] = rerun
            result['comparison_on_other_metadata'] = compare_orders(dj_rows, rerun['order'], other_order, **settings)
        else:
            result['replanned_on_other_metadata'] = None
            result['replan_reason'] = 'Complete unambiguous exported BPM and key required; no numeric key encoding is guessed'
    result['experiment_controls'] = {'seed': args.seed, 'first_id': args.first, 'last_id': args.last,
                                    'order_objective': args.order_objective, 'search_seconds': args.search_seconds,
                                    'djs_key_source': args.djs_key_source,
                                    'dj_settings': read_json(args.dj_settings) if args.dj_settings else None}
    if Path(args.our_order).suffix.lower() == '.json':
        original = read_json(args.our_order)
        if isinstance(original, dict) and original.get('settings'):
            expected = dict(mode=args.harmonic_mode, priority=args.priority,
                            direction=args.direction, bpm_tolerance=args.bpm_tolerance)
            result['input_plan_settings'] = original['settings']
            result['comparison_objective_differs_from_input_plan'] = original['settings'] != expected
            result['comparison_search_differs_from_input_plan'] = original.get('order_objective', 'weighted') != args.order_objective
    write_json(Path(args.work) / 'harmonize_comparison.json', result)
    print(f"Comparison written: {Path(args.work) / 'harmonize_comparison.json'}", flush=True)
    return result


def _harmonize_examples(manifest_path, *, priority_aware=False):
    from .harmonize_compare import load_order
    manifest = Path(manifest_path)
    examples = []
    for entry in read_json(manifest):
        if entry.get('training_eligible') is False and not (
                priority_aware and entry.get('priority_aware_training_eligible') is True):
            continue
        source = entry['records']
        if isinstance(source, str):
            source = manifest.parent / source
            records = _records(source)
        else:
            records = source
        order = entry['order']
        if isinstance(order, str):
            order = load_order(manifest.parent / order, records)
        # Keep cohort/mode provenance and other descriptive manifest metadata.
        # Only musical records and the demonstrated order enter fitted features.
        examples.append(dict(entry, records=records, order=order))
    return examples


def harmonize_learn(args):
    examples = _harmonize_examples(args.examples, priority_aware=args.learner == 'priority')
    if args.learner == 'priority':
        from .harmonize_modes import fit_priority_mode_ranker_fixed, rank_mode_candidates, _prepare
        from .harmonize_priority import _example_controls
        profile = fit_priority_mode_ranker_fixed(examples, min_candidates=args.min_candidates)
        write_json(Path(args.work) / 'priority_mode_ranker_profile.json', profile)
        diagnostics = []
        controls = [_example_controls(example) for example in examples]
        for example, context in zip(_prepare(examples, args.min_candidates), controls):
            counts = dict(steps=0, literal_top3=0, unique_top1=0, blocked=0)
            for current, pool in example['queries']:
                ranked = rank_mode_candidates(current, pool, profile, mode=example['mode'], **context)
                identity = str(pool[0].get('id') or pool[0].get('path'))
                target = next(row for row in ranked['candidates'] if row['id'] == identity)
                counts['steps'] += 1
                counts['literal_top3'] += identity in ranked['shortlist_ids']
                counts['unique_top1'] += target['rank'] == 1 and target['tie_count'] == 1
                counts['blocked'] += not target['eligible']
            diagnostics.append(dict(name=example['name'], mode=example['mode'], routing_controls=context, **counts))
        result = dict(scope='Training-set diagnostics after fixed-option fit; not independent validation',
            training_only=True, independent_validation=False, selection=profile['selection'], rows=diagnostics)
        write_json(Path(args.work) / 'priority_mode_ranker_training_diagnostics.json', result)
        print(f"Fixed priority prototype and training-only diagnostics written: {args.work}; defaults unchanged", flush=True)
        return result
    if args.learner == 'modes':
        from .harmonize_modes import FAMILIES, cross_validate_mode_ranker, fit_mode_ranker
        result = cross_validate_mode_ranker(examples, feature_families=FAMILIES,
                                           min_candidates=args.min_candidates)
        write_json(Path(args.work) / 'mode_ranker_validation.json', result)
        profile = fit_mode_ranker(examples, feature_families=FAMILIES,
                                  min_candidates=args.min_candidates)
        write_json(Path(args.work) / 'mode_ranker_profile.json', profile)
        print(f"Mode-aware pool ranker and source-cohort validation written: {args.work}; defaults unchanged", flush=True)
        return result
    if args.learner == 'ranker':
        from .harmonize_ranker import cross_validate_ranker, fit_ranker
        result = cross_validate_ranker(examples, min_candidates=args.min_candidates,
                                       mode=args.harmonic_mode)
        write_json(Path(args.work) / 'successor_ranker_validation.json', result)
        profile = fit_ranker(examples, min_candidates=args.min_candidates)
        write_json(Path(args.work) / 'successor_ranker_profile.json', profile)
        print(f"Experimental local ranker and held-out validation written: {args.work}; defaults unchanged", flush=True)
        return result
    from .harmonize_calibration import cross_validate_successor_controls
    result = cross_validate_successor_controls(examples, min_candidates=args.min_candidates)
    write_json(Path(args.work) / 'successor_calibration.json', result)
    print(f"Held-out successor calibration written: {Path(args.work) / 'successor_calibration.json'}", flush=True)
    return result


def harmonize_rank(args):
    from .harmonize_ranker import rank_remaining_candidates
    records = _records(args.records)
    by_id = {str(r.get('id') or r.get('path')): r for r in records}
    if len(by_id) != len(records):
        raise ValueError('Track IDs must be unique')
    prefix = read_json(args.played_prefix) if args.played_prefix else [args.current]
    if (not isinstance(prefix, list) or not prefix or any(not isinstance(i, str) for i in prefix)
            or len(set(prefix)) != len(prefix) or not set(prefix) <= set(by_id)
            or prefix[-1] != args.current):
        raise ValueError('Played prefix must contain distinct known IDs and end with the current track')
    played = set(prefix)
    remaining = [r for i, r in by_id.items() if i not in played]
    from .presets import ordering_profile
    profile = ordering_profile(args.preset) if getattr(args, 'preset', None) else read_json(args.profile)
    if profile.get('model_version') in {'superdj-mode-pool-ranker-2', 'superdj-mode-priority-ranker-3',
                                       'superdj-mode-priority-ranker-4'}:
        from .harmonize_modes import rank_mode_candidates
        result = rank_mode_candidates(by_id[args.current], remaining, profile, mode=args.harmonic_mode,
            priority=_routing_priority(args), bpm_tolerance=getattr(args, 'bpm_tolerance', None))
    else:
        if (getattr(args, 'routing_priority', None) is not None or getattr(args, 'priority', None) is not None
                or getattr(args, 'bpm_tolerance', None) is not None):
            raise ValueError('Routing controls require a mode ranking profile')
        result = rank_remaining_candidates(by_id[args.current], remaining, profile, mode=args.harmonic_mode)
    result.update(current_id=args.current, played_prefix=prefix,
                  remaining_ids=[str(r.get('id') or r.get('path')) for r in remaining],
                  whole_path_optimized=False)
    if getattr(args, 'preset', None):
        result['ordering_preset'] = args.preset
    write_json(Path(args.work) / 'next_track_rankings.json', result)
    print(f"Experimental remaining-track ranks written: {args.work}; whole-path order unchanged", flush=True)
    return result


def _routing_priority(args):
    """Explicit categorical override; numeric endpoints only, no middle guess."""
    from .harmonize import _number
    from .harmonize_priority import routing_controls
    numeric = getattr(args, 'priority', None)
    if numeric is not None:
        numeric = _number(numeric, 'priority')
        if not 0 <= numeric <= 1:
            raise ValueError('priority must be from0(BPM) to1(key)')
    explicit = getattr(args, 'routing_priority', None)
    if explicit is not None:
        return routing_controls(explicit, getattr(args, 'bpm_tolerance', None))['priority']
    return 'bpm' if numeric == 0 else 'key' if numeric == 1 else 'unknown'


def _planning(parser, seed=True):
    from .defaults import STYLE_CHOICES, HARMONIC_MODES, ENERGY_ARCS
    parser.add_argument("--style", choices=STYLE_CHOICES, default=None,
                        help="Mixing curves: portable default zhilin; sync/default selects ordinary SYNC")
    parser.add_argument("--harmonic-mode", choices=HARMONIC_MODES, default=None,
                        help="Key preference: Mood for DJ Zhilin by default; explicit choices override it")
    _playback_options(parser)
    parser.add_argument("--mode", choices=("auto", "fixed"), default="auto")
    parser.add_argument("--fixed-order", help="JSON array of every track id, in user order")
    parser.add_argument("--transition-overrides", help="Private JSON array of {from,to,cue_locks?,overlap_bars?} for existing adjacent pairs")
    parser.add_argument("--first")
    parser.add_argument("--last")
    parser.add_argument("--energy-arc", choices=ENERGY_ARCS, default=None,
                        help="Musical development: portable default build; explicit order always wins")
    parser.add_argument("--max-tempo-change", type=float, default=0.06)
    parser.add_argument("--no-tempo-reset", action="store_true", help="Require a bounded common tempo; disallow native-tempo fallback bridges")
    if "--tempo-ramp-max-change" not in parser._option_string_actions:
        parser.add_argument("--tempo-ramp-max-change", type=float, default=None,
                            help="Opt in to wider shared-tempo plans; disabled by default")
    if seed:
        parser.add_argument("--seed", type=int, default=0)


def _playback_options(parser):
    parser.add_argument('--long-play',action='store_true',help='Explicitly request long track playback; default CUE chapter target 360s, separate full-deck cap 420s')
    parser.add_argument('--track-play-seconds',type=float,help='Time between CUE starts: ordinary 180–240s; longer values require --long-play; full deck separately capped')


def _programme_options(parser):
    parser.add_argument('--duration-seconds',type=float,
                        help='Opt in to an approximate verified programme duration (±10%%), strict 80%% ordinary chapters; automatic folder selection can replan with reserves')
    parser.add_argument('--reserve-count',type=int,
                        help='Initial/next bounded batches of unused automatic folder reserves (0–32); requires --duration-seconds')
    parser.add_argument('--max-chapter-exceptions',type=int,
                        help='Additional explicit cap on chapters outside 180–240s; requires --duration-seconds')


def _rendering(parser):
    parser.add_argument("--sample-rate", type=int, default=44100, help=argparse.SUPPRESS)
    parser.add_argument("--output", required=True)
    parser.add_argument("--name", default="AI_Super_DJ_001")
    parser.add_argument("--audamcp", required=True, help="Audited external checkout")
    parser.add_argument("--bitwize", required=True, help="Audited external checkout")
    parser.add_argument("--git", default="git")
    parser.add_argument("--rubberband", required=True)
    parser.add_argument("--prepared", help="Private JSON of existing FLOAT preparations")
    parser.add_argument("--noise-profiles", help="Explicit noise-only reference files by track id")
    parser.add_argument("--transition-bars", type=int, choices=(8, 16, 32), default=32)
    parser.add_argument("--max-intro-trim-seconds", type=float, default=32.0,
                        help="Maximum intro skipped to reach a stable musical transition window")
    parser.add_argument("--target-lufs", type=float, default=-14.0)
    parser.add_argument("--allow-unverified", action="store_true", help="Allow explicitly labelled free-time short transitions when grids are uncertain")
    parser.add_argument("--allow-hard-cut", action="store_true", help="Explicitly permit deliberate zero-overlap tempo resets; disabled by default")
    parser.add_argument("--tempo-conflict-policy", choices=("auto", "sync", "adaptive", "shared_tempo", "review", "echo_bridge"), default="sync",
                        help="Default SYNC uses one integrated phase and tempo curve for both decks")
    parser.add_argument("--sync-max-change", type=float, default=0.40,
                        help="Temporary rate change cap during shared SYNC, not the main track sections")
    parser.add_argument("--sync-transition-bars", type=int, choices=(2, 4, 8, 16, 32), default=None,
                        help="Override conflict overlap length; default long: 32 bars, or 16 above 20%% temporary rate change")
    if "--tempo-ramp-max-change" not in parser._option_string_actions:
        parser.add_argument("--tempo-ramp-max-change", type=float, default=None,
                            help="Explicit shared-tempo cap; a supplied plan can restrict it further")
    parser.add_argument("--tempo-ramp-seconds", type=float, default=15.0,
                        help="Smooth tempo change in output seconds (10 to 20); default 15")
    parser.add_argument("--native-exit-seconds", type=float, default=8.0,
                        help="Short outgoing-only vinyl overlap with native incoming tempo (4 to 20 seconds)")
    parser.add_argument("--bridge-overlap-beats", type=float, default=8.0,
                        help="Echo bridge length in incoming beats (4 to 32), not a beatmatched phrase")
    parser.add_argument("--no-mp3", action="store_true")
    parser.add_argument("--rolling-storage", action="store_true",
                        help="Use two live decks and verified rolling premix for FLAC-only rendering")
    parser.add_argument("--review-attacks", action="store_true",
                        help="Audit attacks on each subdivision before and after stretching without moving cues")
    parser.add_argument("--retain-native-attacks", action="store_true",
                        help="Allow verified original attack and bass samples when stretching loses their identity")
    parser.add_argument("--overwrite", action="store_true")


def main(argv=None):
    from .resource_limits import cli_limit_scope
    with cli_limit_scope(argv):
        return _main(argv)


def _main(argv=None):
    parser = argparse.ArgumentParser(prog="ai-super-dj", description="AI Super DJ: offline analysis, ordering, rendering and verified export")
    subs = parser.add_subparsers(dest="command", required=True)
    mp = subs.add_parser("make", help="One file to mastered FLAC; multiple files to mixed FLAC")
    mp.add_argument("inputs", nargs="+", help="Audio files or a folder")
    from .defaults import STYLE_CHOICES, HARMONIC_MODES, ENERGY_ARCS
    mp.add_argument("--style", choices=STYLE_CHOICES, default=None)
    mp.add_argument("--harmonic-mode", choices=HARMONIC_MODES, default=None)
    mp.add_argument("--energy-arc", choices=ENERGY_ARCS, default=None)
    _playback_options(mp)
    _programme_options(mp)
    mp.add_argument('--allow-repeats',action='store_true',help='Explicitly allow previously used sources in automatic folder selection')
    mp.add_argument('--require-unused-sources', action='store_true',
                    help='Check a selected list against completed sets on admission and before publishing')
    mp.add_argument("--keep-order", action="store_true", help="Keep supplied file order")
    mp.add_argument("--programme-manifest", help="Use a preselected automatic programme for the supplied audio files")
    mp.add_argument("--output")
    mp.add_argument("--name")
    mp.add_argument("--work", help=argparse.SUPPRESS)
    mp.add_argument("--cache", help="Opt in to a persistent content cache outside the repository")
    mp.add_argument("--no-cache", action="store_true", help="Use temporary scratch only; remove it after the run")
    mp.add_argument("--rolling-storage", action="store_true", help="Render one pair of decks at a time")
    mp.add_argument("--review-attacks", action="store_true",
                    help="Audit attacks on each subdivision before and after stretching without moving cues")
    mp.add_argument("--retain-native-attacks", action="store_true", help="Allow verified native attack preservation")
    mp.add_argument('--cache-max-gib', type=float, help='Maximum persistent cache size; default 50 GiB, no unlimited mode')
    mp.add_argument('--scratch-root', help='Temporary working folder, preferably outside cloud sync')
    mp.add_argument('--scratch-max-gib', type=float, help='Maximum temporary working storage; default 64 GiB')
    mp.add_argument('--storage-setup', action='store_true', help='Choose storage folders and limits before starting')
    mp.add_argument('--keep-work', action='store_true', help='Explicit debug retention of --work; still subject to its size limit')
    mp.add_argument("--jobs", type=int, choices=range(1,5), help="Bound independent track tasks (1-4)")
    mp.add_argument("--cpu-jobs", type=int, choices=range(1,5), help="Separate CPU preparation/render limit (1-4); resource checks may reduce it")
    revision = subs.add_parser('revise', help='Repair a transition or remove tracks and replan the remaining suffix')
    revision.add_argument('--manifest', required=True)
    change = revision.add_mutually_exclusive_group(required=True)
    change.add_argument('--drop', nargs='+', help='Track ids to remove; replan from the first removed position')
    change.add_argument('--transition', nargs=2, metavar=('FROM','TO'), help='Choose another window for this adjacent pair')
    revision.add_argument('--output', required=True)
    revision.add_argument('--name', required=True, help='New output name; previous audio remains untouched')
    revision.add_argument('--cache')
    revision.add_argument('--no-cache', action='store_true')
    revision.add_argument('--jobs', type=int, choices=range(1,5))
    revision.add_argument('--cpu-jobs', type=int, choices=range(1,5))
    ap = subs.add_parser("analyze")
    ap.add_argument("--work", required=True)
    _audio(ap); _source(ap)
    pp = subs.add_parser("plan")
    pp.add_argument("--work", required=True); pp.add_argument("--records", required=True)
    _planning(pp)
    hp = subs.add_parser("harmonize", help="Experimental whole-playlist BPM/key ordering and project archive test pack")
    hp.add_argument("--records", required=True); hp.add_argument("--work", required=True)
    _harmonic_options(hp)
    _harmonic_search_options(hp)
    hp.add_argument("--first"); hp.add_argument("--last")
    hp.add_argument("--locked-chains", help="Private JSON array of disjoint adjacent id chains")
    hp.add_argument("--seed", type=int, default=0)
    hp.add_argument("--beam-width", type=int, default=512)
    from .presets import ORDERING_PRESETS
    profile_options = hp.add_mutually_exclusive_group()
    profile_options.add_argument("--ranking-profile", help=argparse.SUPPRESS)
    profile_options.add_argument("--preset", choices=ORDERING_PRESETS,
                                 help="Portable ordering profile; route-v2 adds a complete-route harmony safeguard, next-v1 gives Top3")
    hp.add_argument("--routing-priority", choices=("key", "bpm", "unknown"),
                    help="Categorical control for an optional priority-aware ranking profile")
    cp = subs.add_parser("harmonize-compare", help="Compare orders on identical metadata; distinguish detector disagreements")
    _harmonic_search_options(cp)
    cp.add_argument("--records", required=True); cp.add_argument("--work", required=True)
    cp.add_argument("--our-order", required=True); cp.add_argument("--other-order", required=True)
    cp.add_argument("--dj-settings", help="Private JSON recording actual app version, slider and locks")
    cp.add_argument("--djs-key-source", choices=("native", "mixedinkey", "original"), default="native",
                    help="Explicit exported key source; unavailable alternate indices fall back with provenance")
    _harmonic_options(cp)
    cp.add_argument("--seed", type=int, default=0)
    cp.add_argument("--first"); cp.add_argument("--last")
    lp = subs.add_parser("harmonize-learn", help="Fit local next-track controls; validate on held-out playlists")
    lp.add_argument("--examples", required=True, help="Private JSON list of {name, records, order}; paths relative to this manifest")
    lp.add_argument("--work", required=True)
    lp.add_argument("--min-candidates", type=int, default=4)
    lp.add_argument("--learner", choices=("controls", "ranker", "modes", "priority"), default="controls", help=argparse.SUPPRESS)
    lp.add_argument("--harmonic-mode", choices=("fuzzy", "mood"), default="fuzzy", help=argparse.SUPPRESS)
    nlp = subs.add_parser("harmonize-rank", help="Experimental local next-track ranks; keeps independent harmony checks")
    nlp.add_argument("--records", required=True)
    rank_profiles = nlp.add_mutually_exclusive_group(required=True)
    rank_profiles.add_argument("--profile", help="Private ranking profile")
    rank_profiles.add_argument("--preset", choices=ORDERING_PRESETS, help="Packaged experimental ordering profile")
    nlp.add_argument("--current", required=True); nlp.add_argument("--work", required=True)
    nlp.add_argument("--played-prefix", help="Private JSON array of played IDs ending with current; omitted means current only")
    nlp.add_argument("--harmonic-mode", choices=("fuzzy", "mood"), default="fuzzy")
    nlp.add_argument("--priority", type=float, help="0=BPM,1=key; intermediate numeric controls remain unknown to the fitted ranker")
    nlp.add_argument("--routing-priority", choices=("key", "bpm", "unknown"))
    nlp.add_argument("--bpm-tolerance", type=float, help="Explicit nullable soft preference for a priority-aware profile")
    rp = subs.add_parser("render")
    rp.add_argument("--work", required=True); rp.add_argument("--records", required=True); rp.add_argument("--plan", required=True)
    _audio(rp); _rendering(rp)
    runp = subs.add_parser("run")
    runp.add_argument("--work", required=True)
    _audio(runp); _source(runp); _planning(runp, seed=False); _rendering(runp)
    _programme_options(runp)
    djp = subs.add_parser("archive-audit", help="Read-only project archive project/CUE/export audit")
    djp.add_argument("--project", required=True, help="Native .djs archive; never modified")
    djp.add_argument("--cue", help="Exported CUE chapters")
    djp.add_argument("--audio", help="Exported audio for duration and optional full-file QA")
    djp.add_argument("--work", required=True, help="Private report folder outside this repository")
    djp.add_argument("--min-track-seconds", type=float, default=60.0)
    djp.add_argument("--include-native-state", action="store_true", help="Preserve complete native metadata in the private report")
    djp.add_argument("--measure", action="store_true", help="Decode and measure the complete exported audio")
    _audio(djp)
    setup = subs.add_parser("setup", help="Fetch pinned external checkouts and optionally official model weights")
    setup.add_argument("--components", required=True); setup.add_argument("--git", default="git")
    setup.add_argument("--download-model", action="store_true"); setup.add_argument("--cache"); setup.add_argument("--checkpoint", default="final0")
    setup.add_argument("--download-cue-model", action="store_true")
    store = subs.add_parser('storage', help='Configure cache location/size and temporary working-storage limit')
    store.add_argument('action', nargs='?', default='status', choices=('status', 'configure', 'off', 'setup'))
    store.add_argument('--cache-root')
    store.add_argument('--cache-max-gib', type=float)
    store.add_argument('--scratch-root')
    store.add_argument('--scratch-max-gib', type=float)
    store.add_argument('--storage-root', help='One folder for generated cache, work and reports')
    store.add_argument('--storage-max-gb',type=float,help='Overall folder budget in decimal GB; default 64')
    limits = subs.add_parser("resource-mode", help="Opt-in bounded background processing; settings affect future runs")
    limits.add_argument("action", nargs="?", default="status", choices=("status", "on", "off", "restore"))
    args = parser.parse_args(argv)
    if args.command == 'storage':
        from .storage_budget import configure, setup
        if args.action == 'setup':
            import sys
            if not sys.stdin.isatty():
                raise ValueError('Interactive setup needs a terminal; use storage configure/off with explicit folder and size options')
            print(json.dumps(setup(), ensure_ascii=False, indent=2))
            return
        print(json.dumps(configure(args.action, cache_root=args.cache_root, cache_max_gib=args.cache_max_gib,
                                   scratch_root=args.scratch_root, scratch_max_gib=args.scratch_max_gib,
                                   storage_root=args.storage_root,storage_max_gb=args.storage_max_gb), ensure_ascii=False, indent=2))
    elif args.command == "resource-mode":
        from .resource_config import configure
        print(json.dumps(configure(args.action), ensure_ascii=False, indent=2))
    elif args.command == "make":
        from .make import make
        return make(args)
    elif args.command == 'revise':
        from .revision import revise
        revise(args)
    elif args.command == "analyze":
        analyze(args)
    elif args.command == "plan":
        plan(args)
    elif args.command == "harmonize":
        harmonize(args)
    elif args.command == "harmonize-compare":
        harmonize_compare(args)
    elif args.command == "harmonize-learn":
        harmonize_learn(args)
    elif args.command == "harmonize-rank":
        harmonize_rank(args)
    elif args.command == "render":
        from .execution import current, execution
        if current() is not None:
            render(args)
        else:
            from .cues import runtime_config
            from .resources import preflight
            runtime = runtime_config()
            records = _records(args.records)
            resources = preflight([row['path'] for row in records],output=args.output,scratch=args.work,
                jobs=runtime.get('jobs'),cpu_jobs=runtime.get('cpu_jobs'),devices=runtime.get('gpu_devices',()),ffprobe=args.ffprobe,sample_rate=args.sample_rate)
            from .reporting import archive_existing_report
            archive_existing_report(Path(args.output)/'performance.json')
            with execution(jobs=resources['jobs'],cpu_jobs=resources['cpu_jobs'],devices=resources['devices'],scratch_root=runtime.get('scratch_root'),
                           report=Path(args.output)/'performance.json') as session:
                session.metrics['resources'] = resources
                session.resource_policy=resources.get('memory_policy',session.resource_policy)
                session.preparation_overlap=resources['preparation_overlap']
                render(args,records=records)
    elif args.command == "run":
        from .execution import execution, current
        from .cues import runtime_config
        runtime = runtime_config()
        from .programme import request_from_args,run_playlist
        request=request_from_args(args)
        programme_playlist=run_playlist(args,request) if request else None
        args._require_unused_sources = _playlist(args).get('require_unused_sources') is True
        resources = None
        if current() is None:
            from .resources import preflight
            from .defaults import playback_defaults
            probes={str(Path(r['path']).resolve()):(r['duration_seconds'],r['sample_rate'])
                    for r in (programme_playlist or {}).get('programme',{}).get('source_probes',[])}
            resources = preflight([row['path'] for row in _playlist(args)['tracks']], output=args.output,
                scratch=args.work, cache=args.cache, jobs=runtime.get('jobs'),
                cpu_jobs=runtime.get('cpu_jobs'),
                devices=runtime.get('gpu_devices',()), ffprobe=args.ffprobe, sample_rate=args.sample_rate,
                rolling_storage=args.rolling_storage,
                target_play_seconds=playback_defaults(long_play=args.long_play,target_play_seconds=args.track_play_seconds)['target_play_range_seconds'][1],
                **({'probe':lambda p:probes[str(Path(p).resolve())]} if probes else {}))
        from .reporting import archive_existing_report
        archive_existing_report(Path(args.output)/'performance.json')
        with execution(args.cache, jobs=resources['jobs'] if resources else 1,
                       cpu_jobs=resources['cpu_jobs'] if resources else None,
                       devices=resources['devices'] if resources else (),
                       report=Path(args.output) / 'performance.json', scratch_root=runtime.get('scratch_root')) as session:
            if resources:
                session.metrics['resources'] = resources
                session.resource_policy=resources.get('memory_policy',session.resource_policy)
                session.preparation_overlap = resources['preparation_overlap']
            args.cache = str(session.root)
            if request:
                from .programme import run as run_programme
                return run_programme(args,programme_playlist,request,session)
            if args.rolling_storage:
                args._analysis_checkpoint = str(Path(args.work).resolve()/'analysis-checkpoint')
            from .pipeline import PreparationPipeline
            pipeline = (PreparationPipeline(args, session)
                        if not args.prepared and not args.rolling_storage and session.preparation_overlap else None)
            try:
                with session.phase('analysis_wall'):
                    records = analyze(args, on_analyzed=pipeline.submit if pipeline else None)
                if (args.rolling_storage and args._require_unused_sources and args.mode == 'auto'
                        and _playlist(args).get('selection') != 'all explicit supplied files retained'):
                    from .rolling_route import render_unused_folder
                    return render_unused_folder(args, records, planner=plan, renderer=render)
                with session.phase('planning_wall'):
                    planned = plan(args, records)
                with session.phase('preparation_wait_wall'):
                    prepared = pipeline.results(records) if pipeline else None
                render(args, records, planned, prepared_data=prepared)
            finally:
                if pipeline:
                    pipeline.close()
    elif args.command == "archive-audit":
        archive_audit(args)
    else:
        from .adapters import setup_components
        setup_components(args.components, args.git)
        if args.download_model:
            from .analysis import prepare_beat_model
            prepare_beat_model(args.checkpoint, cache_dir=args.cache, allow_download=True)
        if args.download_cue_model:
            from .cues import download_checkpoint
            download_checkpoint(Path.home() / ".cache" / "superdj" / "cue-detr")
