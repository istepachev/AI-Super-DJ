"""Within one rolling render, reuse only closed, verified PCM before a changed join."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import os
import pickle

import soundfile as sf

from .execution import sha256 as file_digest

_current = ContextVar('rolling_prefix', default=None)


def _token(path):
    stat = path.stat()
    if path.resolve(strict=True) != path or stat.st_nlink != 1:
        raise ValueError('Rolling prefix no longer has an exclusive path')
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


@contextmanager
def local_retries(enabled, *, shared_root=None):
    """Keep the accepted prefix for local retries and compatible proposals."""
    inherited = _current.get()
    if (enabled and inherited is not None and
            (shared_root is None or inherited.shared_root == Path(shared_root).resolve(strict=True))):
        yield inherited
        return
    state = Prefix(shared_root) if enabled else None
    token = _current.set(state)
    try:
        yield state
    finally:
        _current.reset(token)
        if state is not None:
            state.discard()


def active_prefix(prepared, prepare):
    # Opaque SDK callbacks and pre-rendered external inputs have no such contract.
    from functools import partial
    from .adapters import single_preparation
    if not prepared and isinstance(prepare, partial) and prepare.func is single_preparation:
        return _current.get()
    return None


def signal_edges(edges):
    """Exclude just unused runner-up reports from the in-process PCM key.

    Keep all other values, including unknown controls. Do not edit the edges
    attached to the original plan or to a previously measured transition.
    """
    diagnostic = {'selected_immediate_rank', 'top3_candidates', 'top7_candidates'}
    return [{k: v for k, v in edge.items() if k not in diagnostic} for edge in edges]


def dependency(record, *inputs):
    # In-process digest only. Never load a pickle or round any clock fields.
    source = (record.get('provenance') or {}).get('source_sha256')
    if not source or record.get('timeline_edit'):
        return None
    # The reviewed renderer supplies the two neighbouring transitions and
    # their selected edges as the final two fields of this 15-field record.
    # An unrecognized caller or a future schema retains every byte.
    if (len(inputs) == 15 and isinstance(inputs[-2], (list, tuple))
            and isinstance(inputs[-1], (list, tuple))
            and all(isinstance(edge, dict) and 'from' in edge and 'to' in edge
                    for edge in inputs[-1])):
        inputs = (*inputs[:-1], signal_edges(inputs[-1]))
    return (record['path'], source, sha256(pickle.dumps((record, inputs), protocol=5)).digest())


def deck_digest(clip):
    # WAV metadata (for example a PEAK timestamp) is not part of the signal.
    def waveform(path):
        digest = sha256()
        with sf.SoundFile(path) as audio:
            for block in audio.blocks(blocksize=262144, dtype='float32', always_2d=True):
                digest.update(block.astype('<f4', copy=False).tobytes())
            return audio.samplerate, audio.channels, audio.frames, digest.digest()
    return tuple(waveform(clip[k]) if clip.get(k) else None
                 for k in ('audio_path', 'aligned_vocal_path'))


@dataclass
class Chapter:
    key: tuple
    clip: dict
    edge: dict | None
    blend: dict | None
    digest: object
    frames: int
    audio: tuple
    warnings: tuple


class Prefix:
    path = None

    def __init__(self, shared_root=None):
        self.shared_root = Path(shared_root).resolve(strict=True) if shared_root else None

    def discard(self):
        if self.path is not None:
            if _token(self.path) != self.token:
                raise ValueError('Refusing to retire a replaced rolling prefix')
            self.path.unlink()
            self.path = None

    def hold(self, writer):
        self.path = writer.path.resolve(strict=True)
        self.token = _token(self.path)
        self.chapters = writer.chapters
        self.rate = writer.rate

    def restore(self, writer, keys, clips, transitions, blends, warnings):
        """Rebuild the last unchanged deck so the outgoing mix is always fresh."""
        from .rolling_premix import _readback
        if self.path is None:
            return 0
        destination = writer.path.absolute()
        transfer = destination != self.path
        if _token(self.path) != self.token:
            raise ValueError('Rolling retry path or contents changed')
        if transfer:
            from .storage_budget import validate_storage_path
            validate_storage_path(destination)
            if (self.shared_root is None or self.path.name != 'premix.partial.wav' or
                    destination.name != self.path.name or destination.exists() or
                    destination.parent.resolve(strict=True) != destination.parent or
                    not destination.is_relative_to(self.shared_root) or not self.path.is_relative_to(self.shared_root) or
                    destination.parent.stat().st_dev != self.token[0]):
                raise ValueError('Rolling retry cannot transfer a verified prefix to this destination')
        common = 0
        for saved, key in zip(self.chapters, keys):
            if key is None or saved.key != key or self.rate != writer.rate:
                break
            if file_digest(key[0]) != key[1]:
                raise ValueError('Original source changed during local recovery')
            common += 1
        if common < 2:
            self.discard()
            return 0
        start = common - 1
        prior, frontier = self.chapters[start-1:start+1]
        _readback(self.path, 0, prior.frames, prior.digest.hexdigest())
        frames = frontier.edge['overlap_frames']
        if frames:
            # The next chapter starts with the accepted incoming mix. Extract
            # that exact mix before trimming, then check it again on append.
            target = writer.directory / f'verified-overlap-{start:02d}.wav'
            if writer.session:
                writer.session.work_budget.check(additional=8*frames+65536)
            with sf.SoundFile(self.path) as source, target.open('xb+') as raw:
                source.seek(prior.frames)
                with sf.SoundFile(raw, 'w', samplerate=writer.rate, channels=2,
                                  subtype='FLOAT', format='WAV') as dest:
                    writer.copy_region(source, dest, frames)
            _readback(target, 0, frames, frontier.blend['pcm_sha256'])
        if transfer:
            if _token(self.path) != self.token:
                raise ValueError('Rolling retry path or contents changed')
            if os.name == 'nt':
                self.path.rename(destination)
            else:
                os.link(self.path, destination)
                try:
                    self.path.unlink()
                except BaseException:
                    destination.unlink()
                    raise
            self.path = destination
            if _token(self.path) != self.token:
                raise ValueError('Transferred rolling prefix identity changed')
        with sf.SoundFile(self.path, 'r+') as audio:
            if (audio.samplerate, audio.channels, audio.subtype, audio.frames) != (
                    writer.rate, 2, 'FLOAT', self.chapters[-1].frames):
                raise ValueError('Rolling prefix geometry changed')
            audio.truncate(prior.frames)
        self.path = None
        writer.created = True
        writer.digest, writer.frames = prior.digest.copy(), prior.frames
        writer.chapters = self.chapters[:start]
        writer.frontier = frontier.audio
        for i, saved in enumerate(writer.chapters):
            clips.append(saved.clip)
            warnings.extend(saved.warnings)
            following = self.chapters[i+1]
            transitions[i] = following.edge
            blends.append(following.blend)
        if frames:
            blends[-1] = dict(frontier.blend, path=str(target))
        self.chapters = []
        return start
