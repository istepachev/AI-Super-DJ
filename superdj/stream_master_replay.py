"""Replay the exact bounded mastering stages without retaining DOUBLE PCM."""

from collections.abc import Callable, Iterator
from itertools import tee

import numpy as np
from scipy import signal
from scipy.ndimage import minimum_filter1d

from . import stream_master as stock


class ReplayAudio:
    """An immutable audio view with a fresh sequential iterator for each pass."""

    energies = stock.FileAudio.energies

    def __init__(self, source, produce: Callable[[], Iterator[np.ndarray]], *, channels=None):
        self.rate, self.frames, self.block = source.rate, source.frames, source.block
        self.channels = source.channels if channels is None else channels
        self.shape = self.frames, self.channels
        self.ndim = 2
        self.blocks = produce


class FilteredAudio(ReplayAudio):
    """Keep the causal IIR state at block boundaries for exact LRA reads."""

    def __init__(self, source):
        super().__init__(source, self._filtered)
        self.source = source
        self.b, self.a = signal.butter(2, 5 / (source.rate / 2), btype='high')
        if not np.all(np.abs(np.roots(self.a)) < 1.):
            raise ValueError('Unstable mastering highpass')
        self.states = []

    def _apply(self, data, states):
        result = np.zeros_like(data)
        for channel in range(self.channels):
            result[:, channel], states[channel] = signal.lfilter(
                self.b, self.a, data[:, channel], zi=states[channel])
        return result

    def _filtered(self):
        capture = not self.states
        timeline = []
        states = np.zeros((self.channels, max(len(self.a), len(self.b)) - 1))
        for block in self.source.blocks():
            if capture:
                timeline.append(states.copy())
            yield self._apply(block, states)
        if capture:
            self.states = timeline

    def __getitem__(self, item):
        if not isinstance(item, slice) or item.step not in (None, 1):
            raise ValueError('Filtered audio supports contiguous frame slices only')
        start, stop, _ = item.indices(self.frames)
        if stop <= start:
            return np.empty((0, self.channels))
        if not self.states:
            raise ValueError('Sequential highpass must be audited before the LRA windows')
        index = start // self.block
        first = index * self.block
        data = self.source.read(first, stop - first)
        return self._apply(data, self.states[index].copy())[start - first:]


def streamed_peak(audio, gain=1.):
    """Use the same global endpoints and FIR halo as the ordinary peak pass."""
    halo = 16
    blocks = iter(audio.blocks())
    pending = np.empty((0, audio.channels))
    previous = pending
    peak = 0.
    for start in range(0, audio.frames, audio.block):
        count = min(audio.block, audio.frames - start)
        extent = min(count + halo, audio.frames - start)
        chunks = [pending]
        buffered = len(pending)
        while buffered < extent:
            block = next(blocks, None)
            if block is None:
                raise ValueError('Incomplete audio during streamed true-peak measurement')
            chunks.append(block)
            buffered += len(block)
        available = np.concatenate(chunks)
        useful = available[:count]
        padded = np.concatenate((previous, available[:extent]))
        if gain != 1.:
            padded = padded * gain
        first = len(previous) * 4
        last = first + count * 4
        for channel in range(audio.channels):
            upsampled = signal.resample_poly(padded[:, channel], up=4, down=1)[first:last]
            peak = max(peak, float(np.max(np.abs(upsampled))))
        previous = np.concatenate((previous, useful))[-halo:]
        pending = available[count:]
    if len(pending) or next(blocks, None) is not None:
        raise ValueError('Streamed true peak received surplus samples')
    return peak


def _limited(audio, clip, gain, ceiling, ahead):
    coefficient = np.exp(-1. / (audio.rate * .1))
    if ahead >= audio.frames:
        envelope = stock._limiter_envelope(audio.blocks, gain, ceiling, coefficient)
        lowest = min((float(np.min(block)) for block in envelope), default=1.)
        for block in audio.blocks():
            yield clip((block * gain) * lowest, ceiling)
        return

    # One shared producer runs the causal stages. The envelope reader only
    # leads the sample reader by the bounded lookahead and one I/O block.
    blocks, envelope_source = tee(audio.blocks())
    envelope = stock._limiter_envelope(lambda: envelope_source, gain, ceiling, coefficient)
    pending = np.empty(0, dtype=np.float64)
    for block in blocks:
        count = len(block)
        required = count + ahead
        chunks, buffered = [pending], len(pending)
        while buffered < required:
            following = next(envelope, None)
            if following is None:
                chunks.append(np.ones(required - buffered, dtype=np.float64))
                break
            chunks.append(following)
            buffered += len(following)
        values = np.concatenate(chunks)
        shifted = minimum_filter1d(values[:required], size=ahead + 1,
                                   origin=-((ahead + 1) // 2))[:count]
        yield clip((block * gain) * shifted[:, None], ceiling)
        pending = values[count:].copy()


def _guard_blocks(audio, clip, ceiling, measured, *, gain=1., mono=False):
    reduction = ceiling / measured if measured > ceiling else None
    for block in audio.blocks():
        scaled = (block[:, :1] if mono else block) * gain
        if reduction is not None:
            scaled *= reduction
        yield clip(scaled, ceiling)


def measured_stages(source, module, *, source_channels, target_lufs, ceiling_db,
                    limiter_lookahead_ms, bypass_highpass, lra_jobs):
    """Measure and regenerate the existing mathematical preset stage for stage."""
    from .lra_parallel import parallel_lra

    original = stock.loudness(source, module.pyln.Meter)
    filtered = source if bypass_highpass else FilteredAudio(source)
    current = original if bypass_highpass else stock.loudness(filtered, module.pyln.Meter)
    if not np.isfinite(current):
        raise ValueError('Mastering input is silent or near-silent')
    with parallel_lra(module, jobs=lra_jobs) as lra_report:
        lra = module._measure_lra(filtered, filtered.rate)

    gain_db = target_lufs - current
    gain, ceiling = 10 ** (gain_db / 20), 10 ** (ceiling_db / 20)
    ahead = int(source.rate * limiter_lookahead_ms / 1000.)
    if ahead:
        limited = ReplayAudio(source, lambda: _limited(filtered, module.soft_clip, gain, ceiling, ahead))
    else:
        input_peak = streamed_peak(filtered, gain)
        limited = ReplayAudio(source, lambda: _guard_blocks(
            filtered, module.soft_clip, ceiling, input_peak, gain=gain))
    final_lufs = stock.loudness(limited, module.pyln.Meter)
    limited_peak = streamed_peak(limited)
    guarded = ReplayAudio(source, lambda: _guard_blocks(
        limited, module.soft_clip, ceiling, limited_peak, mono=source_channels == 1),
        channels=source_channels)
    peak = streamed_peak(guarded)
    result = dict(original_lufs=original, final_lufs=final_lufs, gain_applied=gain_db,
                  final_peak=20 * np.log10(peak) if peak > 0 else float('-inf'))
    if lra is not None:
        result['lra'] = lra
    return guarded, result, lra_report
