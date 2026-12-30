"""Minimal single-file enhancement / multi-file set entry point."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json
import subprocess

from .cues import runtime_config
from .storage import MEDIA, private_path, write_json


def collect(inputs):
    files = []
    for value in inputs:
        source = Path(value).expanduser().resolve(strict=True)
        if source.is_dir():
            files.extend(sorted((p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in MEDIA), key=lambda p: str(p).casefold()))
        elif source.suffix.lower() in MEDIA:
            files.append(source)
        else:
            raise ValueError("Input must be an audio file or music folder")
    if not files or len(set(files)) != len(files):
        raise ValueError("Provide nonempty, unique audio inputs")
    return files


def _make(args):
    from .adapters import master_set, prepare_tracks
    from .quality import export_audio, measure_audio
    files = collect(args.inputs)
    require_unused = getattr(args, 'require_unused_sources', False)
    if require_unused and (getattr(args, 'allow_repeats', False) or len(files) < 2):
        raise ValueError('A history-checked set requires multiple tracks and excludes repeat mode')
    runtime = runtime_config()
    folder_input=len(args.inputs)==1 and Path(args.inputs[0]).expanduser().is_dir()
    from .programme import request_from_args,select_pool,rolling_pool_options
    request=request_from_args(args);selection=None
    if request and len(files)<2:
        raise ValueError('Approximate-duration programme requires multiple audio sources')
    exclusions=[]
    if getattr(args, 'programme_manifest', None):
        from .storage import read_json
        from .storage_budget import validate_storage_path
        manifest_path = private_path(args.programme_manifest)
        validate_storage_path(manifest_path)
        selection = read_json(manifest_path)
        metadata = selection.get('programme', {})
        selected = [Path(row['path']).resolve(strict=True) for row in selection.get('tracks', ())]
        if (not request or metadata.get('automatic_selection') is not True or not require_unused
                or metadata.get('allow_repeats') or metadata.get('remaining_paths')):
            raise ValueError('A preselected automatic programme requires duration and unused-source validation')
        if len(selected) != len(files) or set(selected) != set(files):
            raise ValueError('The preselected manifest must match the supplied audio files exactly')
        exclusions = metadata.get('excluded_previous_sources', [])
    elif request and folder_input:
        retained=(private_path(args.work)/'programme_playlist.json') if getattr(args,'keep_work',False) and args.work else None
        if retained is not None and retained.is_file():
            from .programme import _resume_playlist, append_new_folder_sources
            from .storage import read_json
            from .storage_budget import validate_storage_path
            validate_storage_path(retained)
            saved=read_json(retained);available=set(files)
            if not all(Path(track['path']).resolve() in available for track in saved['tracks']):
                raise ValueError('Retained programme includes a source outside the supplied folder')
            append_new_folder_sources(saved,files,allow_repeats=getattr(args,'allow_repeats',False))
            selection=_resume_playlist(saved,saved,request,allow_repeats=getattr(args,'allow_repeats',False),
                                       ffprobe=runtime.get('ffprobe','ffprobe'))
        else:
            selection=select_pool(files,request,ffprobe=runtime.get('ffprobe','ffprobe'),
                                  allow_repeats=getattr(args,'allow_repeats',False),**rolling_pool_options(args))
        files=[Path(row['path']) for row in selection['tracks']]
        exclusions=selection['programme']['excluded_previous_sources']
    elif len(files)>1 and folder_input and not getattr(args,'allow_repeats',False):
        from .history import unseen_files
        files,exclusions=unseen_files(files)
        if not files:raise ValueError('No unused tracks remain in the folder; provide another collection or explicitly allow repeats')
    from .defaults import planning_defaults,playback_defaults
    preferences = planning_defaults(style=getattr(args, 'style', None),
        harmonic_mode=getattr(args, 'harmonic_mode', None),
        energy_arc=getattr(args, 'energy_arc', None), runtime=runtime)
    playback_defaults(long_play=getattr(args,'long_play',False),target_play_seconds=getattr(args,'track_play_seconds',None))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%f")
    output = private_path(args.output or runtime.get('private_output_root') or runtime.get("output_root") or files[0].parent / "AI_Super_DJ")
    from .storage_budget import validate_storage_path
    validate_storage_path(output)
    from .execution import current
    work = private_path(args.work or current().work)
    if args.work:
        work = current().watch_work(work) if getattr(args, "keep_work", False) else current().new_work(work)
        if not getattr(args, 'keep_work', False):
            args._temporary_work = work
    args._performance_output = output
    output.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    from .naming import dated_name
    title=args.name or (files[0].stem+'_AI_Master' if len(files)==1 else files[0].parent.name)
    name=dated_name(title)
    if not name or Path(name).name != name or any(c in name for c in '/\\:'):
        raise ValueError("Use a simple output filename stem")
    if (output / f"{name}.flac").exists():
        raise FileExistsError("Choose a new name: an existing master is never overwritten")
    from .render_index import enable as enable_render_index
    enable_render_index(current(),str(output/name),track_count=(len(selection['programme']['primary_ids']) if selection else len(files)),
        **({'programme_limit_enabled':False} if selection else {}))
    for key in ("audamcp", "bitwize"):
        if not runtime.get(key):
            raise ValueError("Run setup and configure private runtime.local.json with audited processor paths")
    ffmpeg, ffprobe = runtime.get("ffmpeg", "ffmpeg"), runtime.get("ffprobe", "ffprobe")
    from .resources import preflight
    probes={str(Path(r['path']).resolve()):(r['duration_seconds'],r['sample_rate'])
            for r in (selection or {}).get('programme',{}).get('source_probes',[])}
    resources = preflight(files, output=output, scratch=work,
        cache=current().root if current().persistent else None,
        jobs=getattr(args,'jobs',None) or runtime.get('jobs'),devices=runtime.get('gpu_devices',()),ffprobe=ffprobe,sample_rate=1,
        **({'rolling_storage': True} if getattr(args, 'rolling_storage', False) else {}),
        cpu_jobs=getattr(args,'cpu_jobs',None) or (None if getattr(args,'jobs',None) is not None else runtime.get('cpu_jobs')),
        target_play_seconds=playback_defaults(long_play=getattr(args,'long_play',False),
            target_play_seconds=getattr(args,'track_play_seconds',None))['target_play_range_seconds'][1],
        **({'programme_max_seconds': request.maximum_seconds} if request and getattr(args, 'rolling_storage', False) else {}),
        **({'probe':lambda p:probes[str(Path(p).resolve())]} if probes else {}))
    current().jobs = resources['jobs']
    current().cpu_jobs = resources['cpu_jobs']
    current().preparation_overlap = resources['preparation_overlap']
    current().devices = tuple(resources['devices'])
    current().resource_policy=resources.get('memory_policy',current().resource_policy)
    current().metrics['resources'] = resources
    short_exclusions=[]
    if folder_input and not selection:
        files,short_exclusions=_folder_short_sources(files,resources['source_probes'])
        write_json(work/'short_source_exclusions.json',short_exclusions)
        if not files:raise ValueError('No source reaches the one-minute minimum in this automatic folder selection')
        resources['source_probes']=[p for p in resources['source_probes'] if Path(p['path']) in set(files)]
    git = runtime.get("git", "git")
    records = selection['tracks'] if selection else [{"id": f"track_{i:02}", "path": str(p)} for i, p in enumerate(files, 1)]
    if require_unused:
        from .programme import assert_new_sources
        assert_new_sources(records)
    playlist=selection or {
        "tracks": records,
        "selection": "automatic folder history filtering" if folder_input else "all explicit supplied files retained",
        "require_unused_sources": require_unused or (folder_input and not getattr(args, 'allow_repeats', False)),
    }
    playlist.update(excluded_previous_sources=exclusions,excluded_short_sources=short_exclusions,workflow_preferences=preferences)
    write_json(work / "playlist.json",playlist)
    if len(files) == 1:
        from .resources import admit_master
        probe = resources['source_probes'][0]
        admit_master(round(probe['duration_seconds']*probe['sample_rate']),probe['sample_rate'])
        before = measure_audio(files[0], ffmpeg=ffmpeg, ffprobe=ffprobe, log=work / "source_qa.log")
        prepared = prepare_tracks(records, work, audamcp=runtime["audamcp"], ffmpeg=ffmpeg, git=git,
                                  sample_rate=before["sample_rate"])
        from .resources import admit_master
        current().metrics['master_admission'] = admit_master(before['decoded_samples'],before['sample_rate'])
        mastered = master_set(prepared[records[0]["id"]]["path"], work / "master.wav", work,
            bitwize=runtime["bitwize"], git=git, target_lufs=-14, ceiling_db=-1.5, limiter_lookahead_ms=0)
        import soundfile as sf
        if sf.info(work / "master.wav").frames != before["decoded_samples"]:
            raise ValueError("Single-file processing changed source timing")
        exports = export_audio(work / "master.wav", output, name, ffmpeg=ffmpeg, ffprobe=ffprobe, mp3=False)
        if exports["flac"]["decoded_samples"] != before["decoded_samples"]:
            raise ValueError("Encoded master changed source timing")
        report = {"source": before, "preparation": prepared, "mastering": mastered, "exports": exports,
                  "scope": "single-file processing, original timing preserved; defect-aware repair, final master, verified lossless encoding",
                  "listening_review": "final master awaiting human audition"}
        write_json(output / f"{name}_manifest.json", report)
        print(f"Completed: {exports['flac']['path']}", flush=True)
        return report
    # Use the same supported stages, including their source, timing and export
    # checks; the simple surface doesn't carry a second renderer implementation.
    from .cli import main
    rates = [row['sample_rate'] for row in resources['source_probes']]
    # One common processing clock: preserve the highest supplied rate, never
    # present resampling of other sources as recovered fidelity.
    sample_rate = max(rates)
    argv = ["run", "--playlist", str(work / "playlist.json"), "--work", str(work),
            "--output", str(output), "--name", name, "--audamcp", runtime["audamcp"],
            "--bitwize", runtime["bitwize"], "--rubberband", runtime.get("rubberband", "rubberband"),
            "--git", git, "--ffmpeg", ffmpeg, "--ffprobe", ffprobe,
            "--style", preferences['style'], "--harmonic-mode", preferences['harmonic_mode'],
            "--energy-arc", preferences['energy_arc'],
            "--mode", "fixed" if args.keep_order else "auto", "--no-mp3",
            "--sample-rate", str(sample_rate)]
    if getattr(args,'long_play',False):argv.append('--long-play')
    if getattr(args,'track_play_seconds',None) is not None:argv += ['--track-play-seconds',str(args.track_play_seconds)]
    if request:
        argv += ['--duration-seconds',str(request.target_seconds)]
        if getattr(args,'reserve_count',None) is not None:argv += ['--reserve-count',str(args.reserve_count)]
        if getattr(args,'max_chapter_exceptions',None) is not None:argv += ['--max-chapter-exceptions',str(args.max_chapter_exceptions)]
        if getattr(args,'allow_repeats',False):argv.append('--allow-repeats')
    argv += ["--cache", str(current().root)]
    if getattr(args, 'rolling_storage', False):
        argv.append('--rolling-storage')
    if getattr(args, 'retain_native_attacks', False):
        argv.append('--retain-native-attacks')
    if getattr(args, 'review_attacks', False):
        argv.append('--review-attacks')
    if runtime.get("beat_checkpoint"):
        argv += ["--checkpoint", runtime["beat_checkpoint"]]
    if runtime.get("beat_device"):
        argv += ["--device", runtime["beat_device"]]
    return main(argv)


def _folder_short_sources(files,probes):
    """Automatic selection may omit sub-minute sources, always with a ledger.

    Explicitly supplied files never enter this helper. Their selected section
    can instead receive a supported loop; source identity is not discarded.
    """
    by_path={Path(p['path']):p for p in probes};kept=[];excluded=[]
    for path in files:
        duration=float(by_path[Path(path)]['duration_seconds'])
        if duration<60:
            excluded.append({'path':str(path),'duration_seconds':duration,'reason':'automatic folder selection: native source below one minute'})
        else:kept.append(path)
    return kept,excluded


def make(args):
    from .execution import execution
    from .reporting import write_performance
    runtime = runtime_config()
    import sys
    if getattr(args, 'storage_setup', False) or (not runtime.get('storage_configured') and sys.stdin.isatty()):
        from .storage_budget import setup
        if not sys.stdin.isatty():
            raise ValueError('Use storage configure/off with folder and size options when no interactive terminal is available')
        setup()
        runtime = runtime_config()
    from .storage_budget import limits, gib
    cache_limit, work_limit = limits(runtime)
    if getattr(args, 'cache_max_gib', None) is not None: cache_limit = gib(args.cache_max_gib, 'cache_max_gib')
    if getattr(args, 'scratch_max_gib', None) is not None: work_limit = gib(args.scratch_max_gib, 'scratch_max_gib')
    scratch_root = getattr(args, 'scratch_root', None) or runtime.get('scratch_root')
    explicit_cache = getattr(args, 'cache', None)
    cache = None if getattr(args, 'no_cache', False) else (explicit_cache or
        (runtime.get('cache_root') if runtime.get('cache_mode') == 'persistent' else None))
    if getattr(args, 'rolling_storage', False) and cache is not None:
        raise ValueError('Rolling storage requires the persistent audio cache to be off')
    jobs = getattr(args,'jobs',None) or runtime.get('jobs',1)
    session = None
    try:
        with execution(cache, jobs=jobs, devices=runtime.get('gpu_devices',()),
                       scratch_root=scratch_root, cache_max_bytes=cache_limit, work_max_bytes=work_limit) as session:
            print(f'Storage: cache {cache_limit/1024**3:g} GiB at {cache}' if cache else 'Storage: persistent cache off', flush=True)
            print(f'Working storage: {work_limit/1024**3:g} GiB maximum, temporary files removed after this run', flush=True)
            if session.storage_root:
                print(f'Total generated storage: {session.work_budget.maximum/1000**3:g} GB at {session.storage_root}',flush=True)
            try:
                return _make(args)
            finally:
                temporary_work = getattr(args, '_temporary_work', None)
                if temporary_work:
                    _retain_work_reports(temporary_work, Path(args.work))
    finally:
        report_root = getattr(args, '_performance_output', None) or args.output or runtime.get('private_output_root') or runtime.get('output_root')
        if report_root and session is not None:
            write_performance(Path(report_root) / 'performance.json', session.metrics)


def _retain_work_reports(work, parent):
    """Preserve small recovery metadata, never a copy of rendered PCM."""
    import shutil
    from .reporting import archive_existing_report
    for name in ('playlist.json','records.json','plan.json','render.json','effective_plan.json',
                 'effective_records.json','prepared.json'):
        source=Path(work)/name
        if source.is_file():
            target=parent/name
            archive_existing_report(target)
            shutil.copy2(source,target)
