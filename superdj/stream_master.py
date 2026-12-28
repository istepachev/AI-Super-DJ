"""Bounded float64 adaptation of the audited ordinary mastering preset.

No context resets at file blocks: IIR and limiter states cross every boundary.
Temporary DOUBLE PCM is disposable scratch, never an installed audio cache.
"""
from pathlib import Path
from contextlib import contextmanager
import ast
import copy
import hashlib
import inspect
import io
import tempfile
import textwrap
import threading
import numpy as np
import soundfile as sf
from scipy import signal
from scipy.ndimage import minimum_filter1d


def _signature(function):
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    return hashlib.sha256(ast.dump(tree.body[0]).encode()).hexdigest()


class Readers:
    """One seekable read handle per file/thread, closed before scratch cleanup."""
    def __init__(self):
        self.streams={}
        self.lock=threading.Lock()

    def __enter__(self):return self

    def get(self,path):
        key=(threading.get_ident(),Path(path))
        with self.lock:
            if key not in self.streams:self.streams[key]=sf.SoundFile(path)
            return self.streams[key]

    def close(self,path=None):
        with self.lock:
            keys=[key for key in self.streams if path is None or key[1]==Path(path)]
            streams=[self.streams.pop(key) for key in keys]
        for stream in streams:stream.close()

    def __exit__(self,*args):self.close()


class FileAudio:
    """Read-only processing layout, with the upstream mono-to-stereo rule."""
    def __init__(self, path, block=65536, *, mono_stereo=False, readers=None):
        if type(block) is not int or block<=0:
            raise ValueError('Mastering block size must be a positive integer')
        self.path = Path(path)
        info = sf.info(self.path)
        self.frames, self.rate = info.frames, info.samplerate
        self.duplicate = mono_stereo and info.channels == 1
        self.channels = 2 if self.duplicate else info.channels
        self.shape = (self.frames, self.channels)
        self.ndim = 2
        self.block = block
        self.readers = readers

    def close(self):
        if self.readers:self.readers.close(self.path)

    def read(self, start, count):
        if self.readers:
            stream=self.readers.get(self.path)
            stream.seek(start)
            data = stream.read(count, dtype='float64', always_2d=True)
        else:
            with sf.SoundFile(self.path) as stream:
                stream.seek(start)
                data = stream.read(count, dtype='float64', always_2d=True)
        return np.repeat(data, 2, axis=1) if self.duplicate else data

    def __getitem__(self, item):
        if not isinstance(item, slice) or item.step not in (None, 1):
            raise ValueError('File audio supports contiguous frame slices only')
        start, stop, _ = item.indices(self.frames)
        return self.read(start, stop-start)

    def blocks(self):
        with sf.SoundFile(self.path) as stream:
            for block in stream.blocks(blocksize=self.block, dtype='float64', always_2d=True):
                if not np.isfinite(block).all():
                    raise ValueError('Invalid mastering PCM')
                yield np.repeat(block, 2, axis=1) if self.duplicate else block

    def energies(self, meter):
        """The exact per-window sums, after stateful upstream K weighting."""
        tg, step = meter.block_size, 1.-meter.overlap
        count = int(np.round(((self.frames/self.rate-tg)/(tg*step)))+1)
        z = np.zeros((self.channels, count))
        states = [[np.zeros(max(len(stage.a),len(stage.b))-1) for _ in range(self.channels)]
                  for stage in meter._filters.values()]
        pending = np.empty((0,self.channels)); origin = 0; done = 0; j = 0
        for block in self.blocks():
            # Match stage ordering and passband multiplication exactly.
            block = block.copy()
            for stage, state in zip(meter._filters.values(), states):
                for ch in range(self.channels):
                    filtered, state[ch] = signal.lfilter(stage.b,stage.a,block[:,ch],zi=state[ch])
                    block[:,ch] = stage.passband_gain * filtered
            pending = np.concatenate((pending,block)); done += len(block)
            while j < count:
                lo = int(tg*(j*step)*self.rate)
                hi = int(tg*(j*step+1)*self.rate)
                if hi > done and done != self.frames:
                    break
                for ch in range(self.channels):
                    z[ch,j] = (1./(tg*self.rate))*np.sum(np.square(pending[lo-origin:hi-origin,ch]))
                j += 1
            keep = int(tg*(j*step)*self.rate) if j<count else done
            pending = pending[keep-origin:].copy(); origin = keep
        if j != count:
            raise ValueError('Incomplete integrated loudness windows')
        return z


_meter_method = None


def loudness(audio, meter_type):
    """Keep the installed meter's gating/reductions; replace only residency."""
    global _meter_method
    original = meter_type.integrated_loudness
    # Deliberately fail closed on unsupported loudness/filter implementations.
    if _signature(original) != _AUDITED_METER:
        raise ValueError('Unsupported loudness meter for bounded mastering')
    from pyloudnorm.iirfilter import IIRfilter
    if _signature(IIRfilter.apply_filter) != _AUDITED_IIR:
        raise ValueError('Unsupported loudness weighting filter')
    if audio.frames < int(audio.rate*.4):
        raise ValueError('Audio must exceed the loudness measurement block')
    if _meter_method is None:
        tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
        body = tree.body[0].body
        # Retain all operations from G onwards, except allocating/recalculating z.
        begin = next(i for i,n in enumerate(body) if isinstance(n,ast.Assign)
                     and any(isinstance(t,ast.Name) and t.id=='G' for t in n.targets))
        kept = []
        for node in body[begin:]:
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='z' for t in node.targets):
                continue
            if isinstance(node,ast.For) and isinstance(node.target,ast.Name) and node.target.id=='i':
                continue
            kept.append(node)
        tree.body[0].body = ast.parse('numChannels=data.channels\nnumSamples=data.frames\nz=data.energies(self)').body+kept
        namespace = dict(original.__globals__)
        exec(compile(ast.fix_missing_locations(tree),__file__,'exec'),namespace)
        _meter_method = namespace[original.__name__]
    return _meter_method(meter_type(audio.rate),audio)


def true_peak(audio):
    """Identical 4x polyphase FIR, with real context and global zero ends."""
    peak = 0.
    # The default 4x resample_poly FIR has support of ten input frames.
    halo = 16
    for start in range(0,audio.frames,audio.block):
        count = min(audio.block,audio.frames-start)
        first, last = max(0,start-halo), min(audio.frames,start+count+halo)
        block = audio.read(first,last-first)
        for ch in range(audio.channels):
            up = signal.resample_poly(block[:,ch],up=4,down=1)
            useful = up[(start-first)*4:(start-first+count)*4]
            peak = max(peak,float(np.max(np.abs(useful))))
    return peak


@contextmanager
def double_writer(path,audio,channels=None):
    channels = audio.channels if channels is None else channels
    fmt = 'RF64' if audio.frames*channels*8+4096 >= 2**32 else 'WAV'
    with sf.SoundFile(path,'w',samplerate=audio.rate,channels=channels,subtype='DOUBLE',format=fmt) as stream:
        yield stream


def highpass(audio,path,cutoff=5):
    b,a = signal.butter(2,cutoff/(audio.rate/2),btype='high')
    if not np.all(np.abs(np.roots(a))<1.):
        raise ValueError('Unstable mastering highpass')
    states = [np.zeros(max(len(a),len(b))-1) for _ in range(audio.channels)]
    with double_writer(path,audio) as output:
        for block in audio.blocks():
            result = np.zeros_like(block)
            for ch in range(audio.channels):
                result[:,ch],states[ch] = signal.lfilter(b,a,block[:,ch],zi=states[ch])
            output.write(result)
    return FileAudio(path,audio.block,readers=audio.readers)


def _release_state(values,coefficient,state):
    result = np.ones(len(values),dtype=np.float64)
    for i in range(len(values)):
        target = values[i]
        if target < state:
            state = target
        else:
            state = coefficient*state+(1.-coefficient)*target
        result[i] = state
    return result,state


_release = None


def release_state(values,coefficient,state):
    global _release
    if _release is None:
        try:
            from numba import njit
            _release = njit(cache=False,fastmath=False)(_release_state)
            probe = np.array([1.,.2,1.,.1,1.])
            actual = _release(probe,.999,.7)
            expected = _release_state(probe,.999,.7)
            if not np.array_equal(actual[0],expected[0]) or actual[1]!=expected[1]:
                raise ValueError('Limiter compilation changed float64 arithmetic')
        except Exception:
            _release = _release_state
    return _release(values,coefficient,state)


@contextmanager
def _processing_streams(audio, path, *, channels=None, inplace=False):
    if not inplace:
        with double_writer(path, audio, channels) as output:
            yield audio.blocks, lambda _start, data: output.write(data)
        return

    if Path(path) != audio.path or audio.channels != 2 or channels not in (None, 2):
        raise ValueError('In-place mastering requires its owned stereo scratch file')
    audio.close()
    with sf.SoundFile(audio.path, 'r+') as stream:
        if stream.format != 'WAV' or stream.subtype != 'DOUBLE' or stream.channels != 2:
            raise ValueError('In-place mastering requires stereo DOUBLE WAV scratch')

        def blocks():
            for start in range(0, audio.frames, audio.block):
                count = min(audio.block, audio.frames-start)
                stream.seek(start)
                block = stream.read(count, dtype='float64', always_2d=True)
                if len(block) != count or not np.isfinite(block).all():
                    raise ValueError('Incomplete or invalid mastering scratch PCM')
                yield block

        def write(start, data):
            stream.seek(start)
            stream.write(data)

        yield blocks, write


def _limiter_envelope(blocks, gain, ceiling, coefficient):
    state = 1.
    for block in blocks():
        peak = np.max(np.abs(block*gain), axis=1)
        needed = np.where(peak>ceiling, ceiling/np.maximum(peak,1e-10), 1.)
        smoothed, state = release_state(needed, coefficient, state)
        yield smoothed


def lookahead(audio, path, module, gain, ceiling_db, ms, release_ms, *, inplace=False):
    ceiling = 10**(ceiling_db/20)
    ahead = int(audio.rate*ms/1000.)
    coefficient = np.exp(-1./(audio.rate*release_ms/1000.))
    window = ahead + 1
    with _processing_streams(audio, path, inplace=inplace) as (blocks, write):
        envelope = _limiter_envelope(blocks, gain, ceiling, coefficient)
        start = 0
        if ahead >= audio.frames:
            lowest = min((float(np.min(block)) for block in envelope), default=1.)
            for block in blocks():
                write(start, module.soft_clip((block*gain)*lowest, ceiling))
                start += len(block)
        else:
            # The next few envelope samples are enough to apply the same
            # forward minimum. Both readers consume a block before writing
            # it, so the in-place route never feeds limited PCM back in.
            pending = np.empty(0, dtype=np.float64)
            for block in blocks():
                count = len(block)
                required = count + ahead
                chunks = [pending]
                buffered = len(pending)
                while buffered < required:
                    following = next(envelope, None)
                    if following is None:
                        chunks.append(np.ones(required-buffered, dtype=np.float64))
                        break
                    chunks.append(following)
                    buffered += len(following)
                values = np.concatenate(chunks)
                shifted = minimum_filter1d(values[:required], size=window,
                                           origin=-(window//2))[:count]
                write(start, module.soft_clip((block*gain)*shifted[:,None], ceiling))
                pending = values[count:].copy()
                start += count
    return FileAudio(path,audio.block,readers=audio.readers)


def reactive(audio,path,module,ceiling_db,*,gain=1.,mono=False,inplace=False):
    # A first pass measures the gained signal, preserving multiplication order.
    class Gained:
        frames,channels,block = audio.frames,audio.channels,audio.block
        def read(self,start,count): return audio.read(start,count)*gain
    measured = true_peak(Gained())
    ceiling = 10**(ceiling_db/20)
    reduction = ceiling/measured if measured>ceiling else None
    channels = 1 if mono else audio.channels
    with _processing_streams(audio, path, channels=channels, inplace=inplace) as (blocks, write):
        start = 0
        for block in blocks():
            # Upstream converts to mono before its final reactive guard.
            block = block[:,:1] if mono else block
            block = block*gain
            if reduction is not None:
                block = block*reduction
            write(start, module.soft_clip(block,ceiling))
            start += len(block)
    return FileAudio(path,audio.block,readers=audio.readers)


class _BoundedFlacOutput(io.BufferedRandom):
    def __init__(self, raw, maximum):
        super().__init__(raw)
        self.maximum = maximum
        self.exceeded = False

    def write(self, data):
        if self.tell() + len(data) > self.maximum:
            self.exceeded = True
            return 0  # libsndfile observes a short virtual-I/O write.
        return super().write(data)


def _wav_pcm24_integers(block, rate, channels):
    # libsndfile's float conversion differs between WAV and FLAC. Quantize
    # with the original WAV codec, then send integer PCM to FLAC unchanged.
    memory = io.BytesIO()
    with sf.SoundFile(memory, 'w', samplerate=rate, channels=channels,
                      subtype='PCM_24', format='WAV') as stream:
        stream.write(block)
    memory.seek(0)
    with sf.SoundFile(memory) as stream:
        return stream.read(dtype='int32', always_2d=True)


def _pcm_digest_update(digest, samples):
    digest.update(np.asarray(samples, dtype='<i4').tobytes())


def write_dithered(audio,path,*,seed=None,compressed_pcm=False):
    """Same two whole-array uniform draws in bounded storage, including mono."""
    first = np.random.default_rng(seed)
    second = copy.deepcopy(first)
    remaining = audio.frames*audio.channels
    while remaining:
        n = min(remaining,audio.block*audio.channels)
        second.uniform(-.5,.5,size=n)
        remaining -= n
    fmt = 'RF64' if audio.frames*audio.channels*3+4096>=2**32 else 'WAV'
    digest = hashlib.sha256() if compressed_pcm else None
    options = {'format': 'FLAC', 'compression_level': 1.0} if compressed_pcm else {'format': fmt}
    with sf.SoundFile(path,'w',samplerate=audio.rate,channels=audio.channels,subtype='PCM_24',**options) as output:
        for block in audio.blocks():
            noise = first.uniform(-.5,.5,size=block.shape)+second.uniform(-.5,.5,size=block.shape)
            noise *= 1./2**23
            samples = block+noise
            if digest is not None:
                samples = _wav_pcm24_integers(samples, audio.rate, audio.channels)
                _pcm_digest_update(digest, samples)
            output.write(samples)
    return digest.hexdigest() if digest is not None else None


def _verify_private_master(path, expected, *, frames, channels, rate):
    digest = hashlib.sha256()
    decoded = 0
    with sf.SoundFile(path) as source:
        if (source.format, source.subtype, source.frames, source.channels, source.samplerate) != (
                'FLAC', 'PCM_24', frames, channels, rate):
            raise ValueError('Compressed private master changed its PCM geometry')
        for samples in source.blocks(blocksize=262144, dtype='int32', always_2d=True):
            _pcm_digest_update(digest, samples)
            decoded += len(samples)
    if decoded != frames or digest.hexdigest() != expected:
        raise ValueError('Compressed private master differs from the original quantized PCM')
    return {'verified_frames': decoded, 'pcm_s32le_sha256': expected,
            'master_format': 'FLAC', 'master_subtype': 'PCM_24'}


def master(input_path,output_path,module,*,target_lufs=-14.,ceiling_db=-1.5,
           limiter_lookahead_ms=5.,block=65536,scratch=None,seed=None,lra_jobs=1,
           bypass_highpass=False,replay_pcm=False,compressed_pcm=False,maximum_master_bytes=None):
    """Ordinary bounded preset; explicit highpass bypass preserves an audited mix phase."""
    if type(bypass_highpass) is not bool:
        raise ValueError("bypass_highpass must be an explicit boolean")
    if type(replay_pcm) is not bool:
        raise ValueError('replay_pcm must be an explicit boolean')
    if type(compressed_pcm) is not bool or compressed_pcm and not replay_pcm:
        raise ValueError('Compressed master requires explicitly selected replay mastering')
    if compressed_pcm and (Path(output_path).suffix.lower() != '.flac'
                          or type(maximum_master_bytes) is not int or maximum_master_bytes <= 0):
        raise ValueError('Compressed replay mastering requires a FLAC path and an exact byte admission')
    from .lra_parallel import parallel_lra
    from .resources import reuse_bounded_master_scratch
    from .storage_budget import validate_storage_path,temporary_parent
    scratch=Path(scratch) if scratch is not None else temporary_parent()
    validate_storage_path(scratch)
    validate_storage_path(output_path)
    scratch.mkdir(parents=True,exist_ok=True)
    _validate_backend(module)
    source = FileAudio(input_path,block,mono_stereo=True)
    source_channels = sf.info(source.path).channels
    reuse = reuse_bounded_master_scratch(source.frames, source_channels,
                                         bypass_highpass=bypass_highpass)
    def input_identity():
        value=source.path.stat()
        return value.st_dev,value.st_ino,value.st_size,value.st_mtime_ns
    original_identity=input_identity()
    if source.channels!=2 or source.frames<source.rate*.4:
        raise ValueError('Bounded ordinary master requires mono/stereo, at least 400 ms')
    if not np.isfinite([target_lufs,ceiling_db,limiter_lookahead_ms]).all() or not 0<=limiter_lookahead_ms<=1000:
        raise ValueError('Invalid bounded mastering settings')
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True,exist_ok=True)
    if replay_pcm:
        from .stream_master_replay import measured_stages

        with Readers() as readers:
            source.readers = readers
            guarded, result, lra_report = measured_stages(
                source, module, source_channels=source_channels, target_lufs=target_lufs,
                ceiling_db=ceiling_db, limiter_lookahead_ms=limiter_lookahead_ms,
                bypass_highpass=bypass_highpass, lra_jobs=lra_jobs)
            pcm = _stage_master(guarded, output_path, seed, input_identity, original_identity,
                                maximum_master_bytes=maximum_master_bytes if compressed_pcm else None)
        return result, dict(mode='bounded', block_frames=block, precision='float64',
                            filter_and_limiter_state_preserved=True, highpass_bypassed=bypass_highpass,
                            lra_parallelism=lra_report, reused_double_scratch=False,
                            replayed_exact_stages=True, temporary_pcm_removed=True,
                            **({'compressed_private_master': pcm} if compressed_pcm else {}))
    with tempfile.TemporaryDirectory(prefix='superdj-master-',dir=scratch) as temporary, Readers() as readers:
        source.readers=readers
        work = Path(temporary)
        original = loudness(source,module.pyln.Meter)
        # A causal infrasonic filter can shift a bass attack already at the
        # acoustic boundary. Bypass only by explicit caller choice; the source
        # is still subject to every master/export timing and true-peak check.
        filtered = source if bypass_highpass else highpass(source,work/'filtered.wav')
        current = original if bypass_highpass else loudness(filtered,module.pyln.Meter)
        if not np.isfinite(current):
            raise ValueError('Mastering input is silent or near-silent')
        with parallel_lra(module,jobs=lra_jobs) as lra_report:
            lra = module._measure_lra(filtered,filtered.rate)
        gain_db = target_lufs-current
        gain = 10**(gain_db/20)
        limited_path = filtered.path if reuse else work/'limited.wav'
        if int(source.rate*limiter_lookahead_ms/1000.)>0:
            limited = lookahead(filtered,limited_path,module,
                                gain,ceiling_db,limiter_lookahead_ms,100.,inplace=reuse)
        else:
            limited = reactive(filtered,limited_path,module,ceiling_db,gain=gain,inplace=reuse)
        if filtered is not source and not reuse:
            filtered.close();filtered.path.unlink()
        final_lufs = loudness(limited,module.pyln.Meter)
        guarded_path = limited.path if reuse else work/'guarded.wav'
        guarded = reactive(limited,guarded_path,module,ceiling_db,
                           mono=source_channels==1,inplace=reuse)
        if not reuse:
            limited.close();limited.path.unlink()
        peak = true_peak(guarded)
        _stage_master(guarded, output_path, seed, input_identity, original_identity)
    result = dict(original_lufs=original,final_lufs=final_lufs,gain_applied=gain_db,
                  final_peak=20*np.log10(peak) if peak>0 else float('-inf'))
    if lra is not None: result['lra']=lra
    return result,dict(mode='bounded',block_frames=block,precision='float64',
                       filter_and_limiter_state_preserved=True,highpass_bypassed=bypass_highpass,
                       lra_parallelism=lra_report,reused_double_scratch=reuse,
                       temporary_pcm_removed=True)


def _stage_master(guarded, output_path, seed, input_identity, original_identity, *, maximum_master_bytes=None):
    # Stage on the destination volume for atomic replacement after full write.
    with tempfile.TemporaryDirectory(prefix='.superdj-master-', dir=output_path.parent) as stage:
        compressed = maximum_master_bytes is not None
        staged = Path(stage) / ('master.flac' if compressed else 'master.wav')
        proof = None
        if compressed:
            from .storage_budget import StorageLimitError

            with staged.open('xb+', buffering=0) as raw, _BoundedFlacOutput(raw, maximum_master_bytes) as output:
                try:
                    expected = write_dithered(guarded, output, seed=seed, compressed_pcm=True)
                    output.flush()
                except Exception as error:
                    if output.exceeded:
                        raise StorageLimitError('Compressed private master reached its admitted extent') from error
                    raise
                if output.exceeded:
                    raise StorageLimitError('Compressed private master reached its admitted extent')
            proof = _verify_private_master(staged, expected, frames=guarded.frames,
                                           channels=guarded.channels, rate=guarded.rate)
        else:
            write_dithered(guarded, staged, seed=seed)
        info = sf.info(staged)
        if (info.frames, info.channels) != (guarded.frames, guarded.channels):
            raise ValueError('Incomplete bounded master')
        if input_identity() != original_identity:
            raise ValueError('Mastering input changed between bounded passes; previous output retained')
        staged.replace(output_path)
        return proof


# Audited upstream mastering revision and installed pyloudnorm 0.2.0.
_AUDITED_METER = 'c5b32d3293579e8344ad2f355322b75c97b67fca50344ab702ee22854ffa3851'
_AUDITED_IIR = '82c8b0c66a96e3b52fbafe2c988a48d161cf8b9eb4d1bb22a4dbc85ad8123e52'
_AUDITED_BACKEND = {'master_track': 'aab63676ab18244a8fee8e7bebbbf34efee8e843d1e16aea1d92ec6d40983cb5', 'apply_highpass': '8a0c3d7f1a024cc4b9e85a6b387bfdcda4366ae39bbc03392d509e33946fa99d', 'soft_clip': '42ced743baa0e58db72bf11f672dff1616e2e6413adb235b253bb3f4af95ba6a', 'measure_true_peak': 'd749af4b2d1f020fe69157ae0cc00e7aab35ae8219637e8a7a8fd601b7519f49', 'limit_peaks': '1e0f2bf7a5167b189822fa4557d4aac7ad4e28410f47efb51be7d918c7510c08', 'limit_peaks_lookahead': '5751a2a5016b1bc6a31fd84078c60fcb370560242f1f02a2671b9751bb999a1b', '_measure_lra': '265f23afdd8607e1170af97b30b62f50831d6537480cae389ad0a94e475a9d10', 'apply_tpdf_dither': '444f51c316b71d8971fe88e1c50ce2760532fbaa6bfe398496ce5f2db0a86f18'}


def _validate_backend(module):
    for name,expected in _AUDITED_BACKEND.items():
        if _signature(getattr(module,name))!=expected:
            raise ValueError('Unsupported bounded mastering backend function: '+name)
    if not _AUDITED_BACKEND:
        raise ValueError('Bounded mastering backend has not been audited')
