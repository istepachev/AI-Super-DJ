"""Fast, bounded, source-coordinate percussion candidates (not drum labels).

Exact verifier observations are separate from spectral candidates. Neither
nominal warping nor absence of a candidate is a certified acoustic refusal.
"""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import numpy as np

VERSION = 'band-flux-tiled-v2'
BANDS = ((35, 105), (105, 210), (210, 2200), (2200, 6500), (6500, 14000))


@dataclass(frozen=True)
class SourceIndex:
    binding: str
    rate: int
    frames: int
    # Centre of the actual measurement window in source samples, not a beat.
    samples: np.ndarray
    family: np.ndarray
    strength: np.ndarray
    uncertainty: int

    def window(self, start, end):
        left, right = np.searchsorted(self.samples, (start, end))
        return slice(left, right)

    def project(self, source, target, *, trim=0):
        source, target = np.asarray(source), np.asarray(target)
        if len(source) != len(target) or len(source) < 2 or not np.all(np.isfinite(source)) or not np.all(np.isfinite(target)) or np.any(np.diff(source) <= 0) or np.any(np.diff(target) <= 0):
            raise ValueError('Invalid monotone renderer map')
        coordinates = self.samples - trim
        valid = (coordinates >= source[0]) & (coordinates <= source[-1])
        low = np.maximum(source[0], coordinates[valid] - self.uncertainty)
        high = np.minimum(source[-1], coordinates[valid] + self.uncertainty)
        return dict(samples=np.rint(np.interp(coordinates[valid], source, target)).astype(np.int64),
                    nominal_low=np.floor(np.interp(low, source, target)).astype(np.int64),
                    nominal_high=np.ceil(np.interp(high, source, target)).astype(np.int64),
                    source_indices=np.flatnonzero(valid), certified_backend_bound=False)

    def grid_offsets(self, expected):
        expected = np.asarray(expected, dtype=np.int64)
        if len(expected) < 2 or np.any(np.diff(expected) <= 0):
            raise ValueError('Ordered independent beat coordinates required')
        right = np.clip(np.searchsorted(expected, self.samples), 1, len(expected)-1)
        left = right-1
        nearest = np.where(abs(expected[right]-self.samples) < abs(expected[left]-self.samples), right, left)
        return nearest, self.samples-expected[nearest]


def scan(blocks, *, rate, prepared_sha256, window=1024, hop=128, tile=256):
    if len(prepared_sha256) != 64 or rate < 8000 or not 0 < hop <= window or tile < 8:
        raise ValueError('Invalid source identity or analysis configuration')
    bins = np.fft.rfftfreq(window, 1/rate)
    weights = np.stack([(bins >= lo) & (bins < hi) for lo, hi in BANDS], axis=1).astype(np.float64)
    taper = np.hanning(window)
    # Fixed tile boundaries guarantee identical latency/threshold regardless
    # of decoder block boundaries. Previous tile is the adaptive reference.
    reference = None; previous = None; carry = None; offset = 0; count = 0
    last = np.full(len(BANDS), -rate, dtype=np.int64)
    events = []; min_gap = round(.045*rate)

    def process(data, n, start):
        nonlocal reference, previous
        frames = np.lib.stride_tricks.sliding_window_view(data, window, axis=0)[::hop][:n]
        spectrum = np.fft.rfft(frames*taper, axis=-1)
        power = (spectrum.real**2+spectrum.imag**2).sum(axis=1)
        energy = np.log1p(power @ weights)
        flux = np.maximum(energy-np.vstack((energy[:1] if previous is None else previous[None,:], energy[:-1])), 0)
        previous = energy[-1].copy()
        if reference is None:
            reference = flux
        median = np.median(reference, axis=0)
        mad = np.median(abs(reference-median), axis=0)
        threshold = np.maximum(.1, median+5*mad)
        row, band = np.nonzero(flux > threshold)
        for i, j in zip(row, band):
            sample = start+int(i)*hop+window//2
            if sample-last[j] >= min_gap:
                events.append((sample, int(j), float(flux[i,j])))
                last[j] = sample
        reference = flux

    for raw in blocks:
        data = np.asarray(raw, dtype=np.float64)
        if data.ndim == 1:
            data = data[:,None]
        if data.ndim != 2 or not 1 <= data.shape[1] <= 8 or len(data) > rate*10 or not np.isfinite(data).all():
            raise ValueError('Invalid prepared input block')
        count += len(data)
        if carry is not None:
            if carry.shape[1] != data.shape[1]: raise ValueError('Channel count changed')
            data = np.concatenate((carry,data))
        pos = 0
        while len(data)-pos >= (tile-1)*hop+window:
            process(data[pos:pos+(tile-1)*hop+window], tile, offset+pos)
            pos += tile*hop
        carry = data[pos:].copy(); offset += pos
    if carry is not None and len(carry) >= window:
        process(carry, (len(carry)-window)//hop+1, offset)
    # Candidate family: sub/kick-like energy, bass-body, middle/snare-like,
    # high transient, hat-like. Not source separation or semantic proof.
    matrix = np.asarray(sorted(events), dtype=np.float64).reshape(-1,3)
    arrays = (matrix[:,0].astype(np.int64), matrix[:,1].astype(np.uint8), matrix[:,2].astype(np.float32))
    for a in arrays: a.flags.writeable = False
    bind = hashlib.sha256(json.dumps([VERSION, prepared_sha256, rate, window, hop, tile]).encode()).hexdigest()
    return SourceIndex(bind,rate,count,*arrays,window//2)


def persist_prepared(root, prepared, hashes, *, lease, admission, session):
    """Called only inside the original admitted preparation session.

    Save one compact content-keyed index per exact mixture/drum input. No
    decoded audio retained; no source record or previous output modified.
    """
    import soundfile as sf
    root=Path(root).resolve();directory=root/'percussion_indices'
    if not directory.resolve().is_relative_to(root):raise RuntimeError('Index root escaped')
    receipts=[]
    for role in ('path','drum_path'):
        if not prepared.get(role):continue
        source=Path(prepared[role]);h=hashes[role]
        lease.verify()
        if session.digest(source)!=h:raise RuntimeError('Prepared input changed before index')
        with sf.SoundFile(source) as f:
            rate=f.samplerate;frames=f.frames
            # Five bands with a 45ms minimum same-family interval.
            maximum_events=(int(frames/(rate*.045))+2)*len(BANDS)
            key=hashlib.sha256(json.dumps([VERSION,h,rate,1024,128,256]).encode()).hexdigest()
            target=directory/(key+'.npz')
            if target.is_file():
                index=load_index(target,expected_binding=key)
                if index.rate!=rate or index.frames!=frames:raise RuntimeError('Retained source index geometry changed')
            else:
                admission('compact_percussion_index',dict(maximum_new_bytes=maximum_events*24+65536,peak_ram_bytes=64*1024**2,finishing_bytes=0))
                directory.mkdir(exist_ok=True)
                index=scan(f.blocks(blocksize=min(rate*2,96000),dtype='float32',always_2d=True),rate=rate,prepared_sha256=h)
                if index.binding!=key or session.digest(source)!=h:raise RuntimeError('Prepared source changed during index')
                temp=target.with_suffix('.new')
                with temp.open('xb') as out:
                    checksum=hashlib.sha256(index.samples.tobytes()+index.family.tobytes()+index.strength.tobytes()).hexdigest()
                    np.savez(out,binding=index.binding,rate=index.rate,frames=index.frames,samples=index.samples,family=index.family,strength=index.strength,uncertainty=index.uncertainty,checksum=checksum)
                    out.flush();os.fsync(out.fileno())
                os.replace(temp,target)
        receipts.append(dict(role=role,source_sha256=h,binding=key,events=len(index.samples),advisory_only=True))
    return receipts


def load_index(path, *, expected_binding):
    with np.load(path,allow_pickle=False) as data:
        bind=str(data['binding']);rate=int(data['rate']);frames=int(data['frames']);uncertainty=int(data['uncertainty'])
        arrays=tuple(data[k] for k in ('samples','family','strength'));checksum=str(data['checksum'])
    s,f,v=arrays
    if (bind!=expected_binding or rate<8000 or frames<0 or uncertainty<0 or any(a.ndim!=1 for a in arrays)
            or not len(s)==len(f)==len(v) or any(a.dtype!=dtype for a,dtype in zip(arrays,(np.int64,np.uint8,np.float32)))
            or np.any(np.diff(s)<0) or np.any(s<0) or np.any(s>=frames) or np.any(f>=len(BANDS)) or not np.all(np.isfinite(v))
            or hashlib.sha256(s.tobytes()+f.tobytes()+v.tobytes()).hexdigest()!=checksum):
        raise RuntimeError('Source index malformed')
    for a in arrays:a.flags.writeable=False
    return SourceIndex(bind,rate,frames,*arrays,uncertainty)
