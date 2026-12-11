"""Independent master checks and export, published only after both succeed."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
import os
import shutil
import tempfile


def _identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _promote(items, directory, overwrite):
    """Preserve existing outputs and roll back our own partial promotion."""
    backup = directory / 'previous'
    backup.mkdir()
    originals = {}
    written = {}
    try:
        for source, target, audio in items:
            if target.exists():
                if audio and not overwrite:
                    raise FileExistsError('Output already exists; choose a new name or explicitly enable overwrite')
                saved = backup / target.name
                try:
                    os.link(target, saved)
                except OSError:
                    shutil.copy2(target, saved)
                originals[target] = saved
                # Same-volume replacement keeps each verified file atomic.
                os.replace(source, target)
            else:
                try:
                    if os.name == 'nt':
                        # Windows rename is atomic and refuses an existing
                        # destination, without retaining a second live name.
                        os.rename(source, target)
                    else:
                        os.link(source, target)
                except FileExistsError:
                    raise
                except OSError:
                    from .delivery import copy_verified
                    copy_verified(source, target)
            written[target] = _identity(target)
    except BaseException:
        for target, identity in reversed(list(written.items())):
            if _identity(target) != identity:
                raise RuntimeError('Concurrent output edit preserved during export rollback')
            if target in originals:
                os.replace(originals[target], target)
            else:
                target.unlink()
        raise


def _stage_compressed_master(master, stage, name, proof, rendered, ffmpeg, ffprobe, *, consume=False):
    """Witness the actual delivery against the PCM recorded before encoding."""
    from .stream_master import _verify_private_master
    from .quality import measure_audio

    target = stage / f'{name}.flac'
    source = Path(master)
    if consume:
        # A session-owned master is disposable, but keep its original name
        # through all checks. A second link would be counted twice at phase exit.
        if source.stat().st_dev != stage.stat().st_dev:
            return None
    else:
        try:
            os.link(source, target)
        except OSError:
            return None
        source = target
    measured = measure_audio(source, ffmpeg=ffmpeg, ffprobe=ffprobe, log=stage / f'{name}_flac_qa.log')
    if measured['true_peak_dbfs'] is None:
        raise ValueError('Silent or invalid compressed master')
    if measured['true_peak_dbfs'] > -1.0:
        if not consume:
            target.unlink()
        return None
    frames = rendered['total_frames']
    if measured['decoded_samples'] != frames or proof['verified_frames'] != frames:
        raise ValueError('Compressed delivery changed the number of decoded frames')
    _verify_private_master(source, proof['pcm_s32le_sha256'], frames=frames,
                           channels=rendered['channels'], rate=rendered['sample_rate'])
    if consume:
        os.rename(source, target)
        measured['path'] = str(target)
    measured['export_gain_db'] = 0.0
    measured['master_pcm_verification'] = {
        'verified': True, 'frames': frames, 'exact_pcm': True, 'maximum_sample_error': 0.0,
        'declared_gain_db': 0.0, 'pcm_s32le_sha256': proof['pcm_s32le_sha256'],
        'comparison': 'every decoded sample against the pre-encoding PCM digest'}
    return {'flac': measured}


def finish_verified(reference, master, rendered, output, name, *, ffmpeg='ffmpeg',
                    ffprobe='ffprobe', mp3=True, overwrite=False, parallel=None, maximum_flac_bytes=None,
                    compressed_master_proof=None, consume_private_master=False):
    from .storage import private_path
    from .integrity import verify_master_rhythm
    from .quality import export_audio
    from .execution import current, phase
    from .resources import available_memory,memory_policy
    output = private_path(output)
    output.mkdir(parents=True, exist_ok=True)
    extensions = ('flac', 'mp3') if mp3 else ('flac',)
    if not overwrite and any((output / f'{name}.{ext}').exists() for ext in extensions):
        raise FileExistsError('Output already exists; choose a new name or explicitly enable overwrite')
    session = current()
    memory = available_memory()
    longest = max((edge.get('overlap_frames', 0) for edge in rendered.get('transitions', [])), default=0)
    required = max(512*1024**2, (longest+2*rendered.get('sample_rate', 0))*2*8*6)
    policy=memory_policy(memory=memory)
    admitted = ((os.cpu_count() or 1) >= 2 and memory is not None and policy['buffer_budget_bytes'] >= required
                and not policy['constrained']
                and (session is None or session.cpu_jobs >= 2))
    parallel = admitted if parallel is None else bool(parallel) and admitted
    if consume_private_master:
        if mp3 or not compressed_master_proof or Path(master).suffix.lower() != '.flac':
            raise ValueError('Private master transfer requires a proven FLAC-only export')
        if Path(master).resolve() == (output / f'{name}.flac').resolve():
            raise ValueError('Private master must differ from the final output')
        # The rhythm reader must have closed its handle before the rename.
        parallel = False
    with tempfile.TemporaryDirectory(prefix='.superdj-export-', dir=output) as temporary:
        stage = Path(temporary)
        def rhythm():
            with phase('master_rhythm_check_wall'):
                return verify_master_rhythm(reference, master, rendered)
        def encode():
            with phase('export_and_checks_wall'):
                if compressed_master_proof and not mp3:
                    ready = _stage_compressed_master(master, stage, name, compressed_master_proof,
                                                     rendered, ffmpeg, ffprobe, consume=consume_private_master)
                    if ready is not None:
                        return ready
                limits = ({'maximum_flac_bytes': maximum_flac_bytes}
                          if maximum_flac_bytes is not None else {})
                return export_audio(master, stage, name, ffmpeg=ffmpeg, ffprobe=ffprobe, mp3=mp3, **limits)
        if parallel:
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(copy_context().run, encode)
                try:
                    checked = rhythm()
                    exports = future.result()
                except BaseException:
                    future.cancel()
                    raise
            if session:
                session.count('parallel_master_check_exports')
        else:
            checked = rhythm()
            if checked.get('verified') is not True:
                raise ValueError('Master rhythm verification did not pass')
            exports = encode()
        if checked.get('verified') is not True:
            raise ValueError('Master rhythm verification did not pass')
        items = []
        for ext in extensions:
            source = Path(exports[ext]['path'])
            if source.resolve().parent != stage.resolve() or not source.is_file():
                raise ValueError('Exporter did not produce a verified staged file')
            items.append((source, output / f'{name}.{ext}', True))
            log = stage / f'{name}_{ext}_qa.log'
            if log.exists():
                items.append((log, output / log.name, False))
        _promote(items, stage, overwrite)
        for ext in extensions:
            exports[ext]['path'] = str((output / f'{name}.{ext}').resolve())
        return checked, exports
