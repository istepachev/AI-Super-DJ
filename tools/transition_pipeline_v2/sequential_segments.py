"""Exact ordered assembly from already accepted float-PCM decks and blends.

This is an assembly adapter, not an audio producer or a quality-gate bypass.
The manifest must bind each source and each transition to its original passed
receipt. A caller supplies a checked, bounded reader for each logical WAV.
Only the two streams for a single chapter are needed at a time. The original
renderer's endpoint fades and float32 arithmetic are used without modification.
"""
from dataclasses import dataclass
from contextlib import contextmanager
import hashlib
import numpy as np


@dataclass(frozen=True)
class Piece:
    identity: str
    audio: str
    audio_sha256: str
    frames: int
    incoming: int
    outgoing: int
    overlap: str | None
    overlap_sha256: str | None
    overlap_pcm_sha256: str | None
    trailing_silence_frames: int = 0

    @property
    def emitted_frames(self):
        # Entering blend belongs to the incoming chapter's physical piece.
        return self.frames - self.outgoing

    def validate(self):
        if not (0 <= self.incoming and 0 <= self.outgoing and self.incoming + self.outgoing < self.frames):
            raise ValueError('Invalid accepted chapter geometry')
        if bool(self.incoming) != bool(self.overlap and self.overlap_sha256 and self.overlap_pcm_sha256):
            raise ValueError('Incoming blend and its passed artifact witnesses are required')
        if self.trailing_silence_frames and self.outgoing:
            raise ValueError('Endpoint padding belongs only to a native ending')


def _geometry(stream, frames, rate):
    if stream.frames != frames or stream.samplerate != rate or stream.channels != 2 or stream.subtype != 'FLOAT':
        raise ValueError('Retained float PCM geometry changed')


def append_piece(piece, writer, checked_reader, *, rate=48000):
    """Copy precisely the stock assembly contribution of one native deck.

    No previous deck, source stem, pitch variant, or abandoned trial is opened.
    checked_reader(logical_path, original_file_sha256) must verify the complete
    original container before yielding a SoundFile with the same PCM bytes.
    """
    from superdj.render import _copy_region
    piece.validate()
    if piece.incoming:
        h=hashlib.sha256(); count=0
        # Verify the entire accepted mixed overlap before appending its bytes.
        with checked_reader(piece.overlap, piece.overlap_sha256) as blend:
            _geometry(blend,piece.incoming,rate)
            for block in blend.blocks(blocksize=262144,dtype='float32',always_2d=True):
                if not np.isfinite(block).all():raise ValueError('Nonfinite accepted overlap')
                h.update(np.asarray(block,dtype='<f4').tobytes());count+=len(block)
            if count!=piece.incoming or h.hexdigest()!=piece.overlap_pcm_sha256:
                raise ValueError('Accepted overlap PCM identity mismatch')
            blend.seek(0)
            for block in blend.blocks(blocksize=262144,dtype='float32',always_2d=True):writer.write(block)
    with checked_reader(piece.audio,piece.audio_sha256) as deck:
        _geometry(deck,piece.frames,rate)
        deck.seek(piece.incoming)
        options=dict(fade_in=not piece.incoming,fade_out=not piece.outgoing)
        if piece.trailing_silence_frames:options['trailing_silence_frames']=piece.trailing_silence_frames
        _copy_region(deck,writer,piece.frames-piece.incoming-piece.outgoing,**options)


def validate_order(pieces):
    pieces=tuple(pieces)
    if not pieces or pieces[0].incoming or len({p.identity for p in pieces})!=len(pieces):
        raise ValueError('Invalid ordered programme')
    for idx,p in enumerate(pieces):
        p.validate()
        if idx and pieces[idx-1].outgoing!=p.incoming:raise ValueError('Adjacent overlap frames disagree')
    return sum(p.emitted_frames for p in pieces)


def append_program(pieces,writer,checked_reader,*,rate=48000):
    pieces=tuple(pieces);frames=validate_order(pieces)
    before=writer.frames
    for piece in pieces:append_piece(piece,writer,checked_reader,rate=rate)
    if writer.frames-before!=frames:raise ValueError('Sequential output frame accounting changed')
    return frames
