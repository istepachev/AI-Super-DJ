"""Write each closed chapter once, then release its session-owned waveform."""
from hashlib import sha256
from pathlib import Path
import os
import re

import numpy as np
import soundfile as sf

from .integrity import WitnessWriter


_OWNED_DECK = re.compile(r'(?:track|voice)-[0-9]{2,}[-\w]*\.wav|verified-overlap-[0-9]{2,}\.wav')


def _retire_wave(path):
    stat = path.stat()
    if path.resolve(strict=True) != path or stat.st_nlink != 1:
        return 0
    path.unlink()
    return stat.st_size


def _retire_percussion(root):
    if not root.is_dir() or root.resolve(strict=True) != root:
        return 0
    return sum(_retire_wave(path) for path in root.rglob('*.wav') if path.is_file())


def retire_refused_decks(directory):
    """Release reusable disk space after a fully refused rolling candidate."""
    from .storage_budget import validate_storage_path

    root = Path(directory).resolve(strict=True)
    validate_storage_path(root)
    for path in root.iterdir():
        if _OWNED_DECK.fullmatch(path.name) and path.is_file():
            _retire_wave(path)
        if re.fullmatch(r'percussion-[0-9]{2,}', path.name):
            _retire_percussion(path)


def _readback(path, start, frames, expected):
    observed = sha256()
    with sf.SoundFile(path) as audio:
        audio.seek(start)
        remaining = frames
        while remaining:
            block = audio.read(min(remaining, 262144), dtype='float32', always_2d=True)
            if not len(block):
                raise ValueError('The written chapter is truncated')
            observed.update(np.asarray(block, dtype='<f4').tobytes())
            remaining -= len(block)
    if observed.hexdigest() != expected:
        raise ValueError('Chapter readback differs from the accepted waveform')


def append_chapter(clip, section, incoming, outgoing, overlap, edge, destination, rate, copy_region):
    """Write the accepted overlap and solo from the same clock used by rendering."""
    from .render import RenderError

    start = destination.frames
    size = clip['output_frames']
    if incoming + outgoing >= size or bool(incoming) != bool(overlap):
        raise ValueError('Invalid verified chapter geometry')
    body = size - incoming - outgoing
    chapter_seconds, solo_seconds = (size-outgoing)/rate, body/rate
    if section.get('duration_budget_basis') == 'chapter interval':
        predicted = section.get('predicted_chapter_seconds')
        if predicted is None or abs(chapter_seconds-predicted) > .05 or chapter_seconds < 60-1/rate:
            raise RenderError(f"{clip['id']}: actual CUE chapter disagrees with its duration budget")
        ordinary = 180-.05 <= chapter_seconds <= 240+.05
        reason = section.get('chapter_duration_exception_reason')
        if not ordinary and not reason and not section.get('allow_long_play'):
            raise RenderError(f"{clip['id']}: shortened CUE chapter has no source or constraint exception")
        clip.update(chapter_in_target_range=ordinary, chapter_duration_exception_reason=reason)
    maximum = section.get('maximum_solo_seconds')
    predicted_solo = section.get('predicted_solo_seconds')
    if ((maximum is not None and solo_seconds > maximum+1/rate)
            or (predicted_solo is not None and abs(solo_seconds-predicted_solo) > .05)):
        raise RenderError(f"{clip['id']}: rendered solo disagrees with the section budget")
    if overlap:
        if sf.info(overlap['path']).frames != incoming:
            raise ValueError('Verified overlap length changed')
        with sf.SoundFile(overlap['path']) as source:
            copy_region(source, destination, incoming)
    with sf.SoundFile(clip['audio_path']) as source:
        if (source.frames, source.samplerate, source.channels) != (size, rate, 2):
            raise ValueError('The rendered deck geometry changed')
        source.seek(incoming)
        phase = (clip.get('warp') or {}).get('constant_output_phase') or {}
        padding = max(0, int(phase.get('advance_frames', 0))) if not outgoing and phase.get('applied') else 0
        copy_region(source, destination, body, fade_in=not incoming, fade_out=not outgoing,
                    trailing_silence_frames=padding)
    clip.update(set_start_frame=start, set_start_seconds=start/rate, start_seconds=start/rate,
                solo_seconds=solo_seconds, chapter_seconds=chapter_seconds,
                solo_start_seconds=(start+incoming)/rate, solo_end_seconds=(start+incoming+body)/rate)
    if edge is not None:
        edge.update(set_start_frame=start, set_end_frame=start+incoming,
                    set_start_seconds=start/rate, set_end_seconds=(start+incoming)/rate)


class RollingPremix:
    def __init__(self, path, directory, rate, session, copy_region):
        self.path = Path(path)
        self.directory = Path(directory).resolve(strict=True)
        self.rate = rate
        self.session = session
        self.copy_region = copy_region
        self.frames = 0
        self.digest = sha256()
        self.retired_bytes = 0
        self.created = False
        self.prefix = self.frontier = None
        self.chapters = []
        self.start = 0

    def resume(self, prefix, keys, clips, transitions, blends, warnings):
        self.prefix = prefix
        if prefix is not None:
            self.start = prefix.restore(self, keys, clips, transitions, blends, warnings)
        return self.start

    def __enter__(self):
        if self.created:
            return self
        # Exclusive creation protects an existing render after a retry.
        with self.path.open('xb+') as raw:
            self.created = True
            with sf.SoundFile(raw, 'w', samplerate=self.rate, channels=2,
                              subtype='FLOAT', format='RF64'):
                pass
        return self

    def __exit__(self, exc_type, *_):
        if exc_type is not None and self.created:
            from .transition_quality import TransitionFailure
            if (self.prefix is not None and issubclass(exc_type, TransitionFailure)
                    and len(self.chapters) >= 2):
                self.prefix.hold(self)
            else:
                self.path.unlink(missing_ok=True)

    def append(self, position, clip, section, edge, outgoing, overlap, *, key=None, warnings=()):
        incoming = edge['overlap_frames'] if edge else 0
        added = clip['output_frames'] - outgoing
        if self.session:
            self.session.work_budget.check(additional=8*added+65536)
        with sf.SoundFile(self.path, 'r+') as stream:
            if stream.frames != self.frames:
                raise ValueError('A rolling premix acquired an unverified suffix')
            stream.seek(self.frames)
            combined = WitnessWriter(stream)
            combined.digest, combined.frames = self.digest.copy(), self.frames
            chapter = WitnessWriter(combined)
            chapter.frames = self.frames
            append_chapter(clip, section, incoming, outgoing, overlap, edge, chapter,
                           self.rate, self.copy_region)
        with self.path.open('rb+') as raw:
            os.fsync(raw.fileno())
        _readback(self.path, self.frames, added, chapter.digest.hexdigest())
        if overlap:
            _readback(self.path, self.frames, incoming, overlap['pcm_sha256'])
        self.digest, self.frames = combined.digest, combined.frames
        if self.prefix is not None:
            from .rolling_prefix import Chapter, deck_digest
            self.chapters.append(Chapter(key, clip, edge, overlap, self.digest.copy(),
                                         self.frames, deck_digest(clip), tuple(warnings)))
        owned = [(clip['audio_path'], f'track-{position+1:02d}-warped.wav'),
                 (clip.get('aligned_vocal_path'), f'voice-{position+1:02d}.wav')]
        if overlap:
            owned.append((overlap['path'], f'verified-overlap-{position:02d}.wav'))
        for value, name in owned:
            expected = self.directory / name
            if value and Path(value) == expected:
                self.retired_bytes += _retire_wave(expected)
        if overlap:
            self.retired_bytes += _retire_percussion(self.directory/f'percussion-{position:02d}')
