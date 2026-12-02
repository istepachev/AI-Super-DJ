"""Exact necessary nominal beat interval check, never an acoustic predictor.

The unchanged native beat-count producer compares the maximum relative
interval deviation against its correction limit. A prefix count of intervals
above that same limit gives the identical negative result using only the
source's observed beat grid, the requested CUE and overlap length. It cannot
prove a successful blend. Unsupported inputs and changed kernels fail open.
"""
from collections import OrderedDict,Counter
import hashlib,inspect,math
import numpy as np

WINDOW_KERNEL='25b1159007aed30b81acb537827610628376bc6b70374cd5657593c17f43e65e'
GRID_KERNEL='fbc8f889f20e356112e414add2ee9b8e3b7ec7389cf6eeb1a2ee6ebbe1557444'
REASON='Native beat-count exception exceeds timing correction limits'


def source_digest(beats,bpm,limit):
    h=hashlib.sha256();h.update(b'nominal-beat-prefix-v1\0');h.update(beats.dtype.str.encode());h.update(beats.tobytes(order='C'));h.update(float(bpm).hex().encode());h.update(float(limit).hex().encode());return h.hexdigest()


class BeatPrefix:
    def __init__(self,beats,bpm,limit):
        self.beats=np.asarray(beats,dtype=float).copy();self.beats.flags.writeable=False
        if self.beats.ndim!=1 or len(self.beats)<2 or not np.all(np.isfinite(self.beats))or np.any(np.diff(self.beats)<=0)or not 0<bpm or not math.isfinite(bpm)or not 0<limit<.5:raise ValueError('Not an exact eligible timing array')
        # Preserve the original expression and float dtype (no approximate
        # millisecond rounding or changed tolerance).
        self.deviation=np.abs(np.diff(self.beats)/(60/bpm)-1)
        self.invalid=np.flatnonzero(self.deviation>limit)
        self.prefix=np.r_[np.int64(0),np.cumsum(self.deviation>limit,dtype=np.int64)]
        self.binding=source_digest(self.beats,bpm,limit);self.bpm=bpm;self.limit=limit

    def check(self,*,cue,region,beat_count,sample_rate,duration,max_trim_seconds):
        if type(beat_count)is not int or beat_count<1 or region not in ('head','tail')or type(sample_rate)is not int or sample_rate<8000:return None
        try:cue=float(cue);duration=float(duration);max_trim_seconds=float(max_trim_seconds)
        except(TypeError,ValueError,OverflowError):return None
        if not all(map(math.isfinite,(cue,duration,max_trim_seconds))):return None
        discarded=cue if region=='head'else duration-cue
        if discarded<0 or discarded>max_trim_seconds+1e-6:return None  # original handles earlier error
        pos=int(np.searchsorted(self.beats,cue,side='left'))
        # np.argmin returns the first tie. Strictly increasing source means
        # that the two nearest candidates from searchsorted are sufficient.
        candidates=[x for x in (pos-1,pos)if 0<=x<len(self.beats)]
        if not candidates:return None
        index=min(candidates,key=lambda x:(abs(self.beats[x]-cue),x))
        if abs(float(self.beats[index])-cue)>1/sample_rate+1e-6:return None
        first=index if region=='head'else index-beat_count;last=first+beat_count
        if first<0 or last>=len(self.beats):return None
        n=int(self.prefix[last]-self.prefix[first]);bad=None
        if n:
            i=int(self.invalid[np.searchsorted(self.invalid,first)])
            if not first<=i<last:raise RuntimeError('Internal interval prefix inconsistency')
            bad=dict(interval_index=i,source_seconds=[float(self.beats[i]),float(self.beats[i+1])],relative_deviation=float(self.deviation[i]))
        return dict(state='REJECT'if n else'PASS_NOMINAL_INTERVALS_ONLY',reason=REASON if n else None,
            source_binding=self.binding,role=region,cue=cue,beat_count=beat_count,beat_indices=[first,last],limit=self.limit,
            sample_rate=sample_rate,source_duration_seconds=duration,max_trim_seconds=max_trim_seconds,invalid_intervals=n,first_invalid=bad)


class BeatPrefixes:
    def __init__(self,stock,maximum_sources=5):
        self.enabled=all(hashlib.sha256(inspect.getsource(fn).encode('utf8')).hexdigest()==expected for fn,expected in ((stock._select_window,WINDOW_KERNEL),(stock._grid,GRID_KERNEL)))
        self.stock=stock;self.cache=OrderedDict();self.maximum_sources=maximum_sources;self.metrics=Counter()

    def get(self,record,limit):
        if not self.enabled:return None
        try:beats=np.asarray(record.get('beats'),dtype=float);bpm=record['bpm'];key=source_digest(beats,bpm,limit)
        except(TypeError,ValueError,KeyError,OverflowError):return None
        if key in self.cache:self.metrics['source_hit']+=1;self.cache.move_to_end(key);return self.cache[key]
        try:index=BeatPrefix(beats,bpm,limit)
        except(ValueError,TypeError,OverflowError):return None
        self.cache[key]=index;self.metrics['source_index_created']+=1
        while len(self.cache)>self.maximum_sources:self.cache.popitem(last=False)
        return index

    def check(self,record,*,cue,region,beat_count,sample_rate,duration,max_trim_seconds,limit=.15):
        index=self.get(record,limit)
        if index is None:return None
        out=index.check(cue=cue,region=region,beat_count=beat_count,sample_rate=sample_rate,duration=duration,max_trim_seconds=max_trim_seconds)
        self.metrics[out['state']if out else'UNKNOWN']+=1
        if out:out['stock_kernel_sha256']=WINDOW_KERNEL;out['source_id']=record['id']
        return out


def proof_for_exact_candidate(index,records,pair,edge,controls):
    """Return only a necessary exact negative for the same explicit native
    SYNC geometry, before the whole-program preview. The caller must not use
    this for loop/riff projections or other producer paths.
    """
    count=edge.get('overlap_beats');locks=edge.get('cue_locks')or{}
    if type(count)is not int or not 8<=count<=256 or edge.get('transition_policy')!='sync' or controls.get('allow_hard_cut')or controls.get('allow_unverified'):return None
    if set(locks)!={'incoming_start_seconds','outgoing_end_seconds'}:return None
    by={r['id']:r for r in records}
    try:max_trim=max(float(controls.get('max_intro_trim_seconds',32.)),max(float(r.get('duration',r.get('duration_seconds')))for r in records))
    except(TypeError,ValueError):return None
    for identity,role,field in ((pair[1],'head','incoming_start_seconds'),(pair[0],'tail','outgoing_end_seconds')):
        r=by[identity];proof=index.check(r,cue=locks[field],region=role,beat_count=count,sample_rate=controls.get('sample_rate',44100),duration=r.get('duration',r.get('duration_seconds')),max_trim_seconds=max_trim,limit=controls.get('max_local_warp_change',.15))
        if proof and proof['state']=='REJECT':return proof
    return None
