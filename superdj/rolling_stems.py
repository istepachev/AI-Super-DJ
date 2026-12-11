"""Keep source profiles during planning and materialize only the current deck."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import soundfile as sf

from .audio import decoded_scope, ffmpeg_executable
from .execution import current, sha256
from .stems import configuration, separate
from .storage_budget import validate_storage_path


def _recipe(config, ffmpeg):
    settings = {'config': config, 'decoder': str(ffmpeg_executable(ffmpeg))}
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def _pcm_digest(path, stem):
    # FLOAT WAV headers can contain different timestamps for identical PCM.
    digest = hashlib.sha256()
    with sf.SoundFile(path) as audio:
        if (audio.subtype, audio.samplerate, audio.channels, audio.frames) != (
                'FLOAT', stem['sample_rate'], 2, stem['frames']):
            raise ValueError('Analysis stem changed format, duration or channel count')
        for data in audio.blocks(blocksize=65536, dtype='float32', always_2d=True):
            digest.update(data.astype('<f4', copy=False).tobytes())
    return digest.hexdigest()


@contextmanager
def _estimate(source, source_hash, directory, config, ffmpeg):
    validate_storage_path(directory)
    directory = Path(directory).resolve(strict=True)
    session = current()
    if session and not session.persistent:
        directory = Path(session.root).resolve(strict=True)
        validate_storage_path(directory)
    with TemporaryDirectory(prefix='source-stems-', dir=directory) as temp, decoded_scope():
        stem = separate(source, source_hash, Path(temp), config, ffmpeg)
        paths = ('path', 'drums_path') if config.get('include_drums') else ('path',)
        digests = {}
        for key in paths:
            path = Path(stem[key]).resolve(strict=True)
            if not path.is_relative_to(Path(temp)):
                raise ValueError('Stem producer returned an artifact outside this deck')
            digests[key] = _pcm_digest(path, stem)
        if current():
            current().work_budget.check()
        yield stem, digests


def analyze_stems(source, source_hash, directory, config, ffmpeg):
    with _estimate(source, source_hash, directory, config, ffmpeg) as (stem, digests):
        profile = {key: value for key, value in stem.items()
                   if key not in ('path', 'drums_path', 'artifact_sha256')}
        profile['rolling_stems'] = {'recipe': _recipe(config, ffmpeg), 'pcm': digests}
        return profile


@contextmanager
def live_record(record, directory, ffmpeg):
    profile = record.get('vocal_stem') or {}
    witness = profile.get('rolling_stems')
    if witness is None:
        yield record
        return
    config = configuration()
    source = Path(record['path']).resolve(strict=True)
    source_hash = record['provenance']['source_sha256']
    if config is None or _recipe(config, ffmpeg) != witness['recipe'] or sha256(source) != source_hash:
        raise ValueError('Source, decoder or stem model changed since analysis')
    with _estimate(source, source_hash, directory, config, ffmpeg) as (stem, digests):
        if digests != witness['pcm'] or (stem['sample_rate'], stem['frames']) != (
                profile['sample_rate'], profile['frames']):
            raise ValueError('Regenerated stem PCM differs from the analyzed source')
        yield {**record, 'vocal_stem': {**profile, **stem}}
