"""Detect repeated percussion underlying louder notes in the stereo recording."""
from collections import defaultdict
from copy import deepcopy

import numpy as np
from scipy.signal import find_peaks, sosfiltfilt
from scipy.fft import rfft, irfft, next_fast_len

from .review_witness import _sos

def _bursts(data, window, rate):
    """Isolated percussion in a narrow band, checked against both flanks."""
    ms=rate/1000
    i=np.arange(len(data)//2-window,len(data)//2+window+1)
    cs=np.r_[0., np.cumsum(np.mean(data**2,axis=1))]
    def level(at,duration):
        k=round(at*ms); w=round(ms*duration)
        return (cs[i+k+w]-cs[i+k])/w
    head=level(0,13)
    past=level(-20,17)
    late=level(28,18)
    contrast=10*np.log10((head+1.e-11)/(past+1.e-11))
    score=contrast+np.minimum(4,10*np.log10((head+1.e-11)/(late+1.e-11)))+.15*10*np.log10(head+1.e-11)
    pts=find_peaks(score,distance=round(15*ms))[0]
    valid=[k for k in pts if contrast[k]>=10 and head[k]>1.e-5 and head[k]>=1.7*late[k]]
    if not valid:return []
    result=[]
    for k in sorted(valid,key=lambda j:-score[j])[:2]:
        pos=i[k]
        w=round(6*ms)
        r=np.arange(pos-w,pos+w)
        threshold=(head[k]-past[k])/np.log((head[k]+1.e-11)/(past[k]+1.e-11))
        start=r[np.argmin(cs[r]-r*threshold)]
        if abs(start-len(data)//2)>window:continue
        result.append((int(start-len(data)//2),float(contrast[k]),float(10*np.log10(head[k]))))
    return result

def _mapmany(tapes,ref,reach,rate):
    """Search a stack of stereo observations with no prescribed lag."""
    length=len(ref);n=next_fast_len(tapes.shape[1]+length-1)
    product=rfft(tapes,n,axis=1)*rfft(ref[::-1],n,axis=0)
    dots=irfft(product.sum(axis=2),n,axis=1)[:,length-1:length+2*reach]
    power=np.cumsum(np.sum(tapes**2,axis=2),axis=1)
    power=np.column_stack((np.zeros(len(power)),power))
    score=dots/np.sqrt(np.maximum((power[:,length:]-power[:,:-length])*np.sum(ref**2),1.e-20))
    peak=score.argmax(1)
    other=np.max(np.where(np.abs(np.arange(score.shape[1])-peak[:,None])>round(.001*rate),score,-1),axis=1)
    best=score[np.arange(len(peak)),peak]
    median=np.median(score,axis=1)
    std=np.maximum(np.median(np.abs(score-median[:,None]),axis=1)*1.483,1.e-5)
    return np.stack([peak-reach,best,best-other,(best-median)/std],axis=1)

def _family(raw,isolated,indices,needed,window,rate, *, beats_per_bar=4):
    hits=defaultdict(list)
    m=raw.shape[1]//2
    reach=round(.012*rate)
    for idx,track in enumerate(isolated):
        neigh=np.flatnonzero(needed & (indices//(4 * beats_per_bar)!=indices[idx]//(4 * beats_per_bar)))
        if not len(neigh):continue
        references=_bursts(track,window,rate)
        for off,contrast,level in references:
            a=m+off-round(.001*rate)
            stack=np.concatenate([sig[neigh,a-reach:m+off+round(.021*rate)+reach] for sig in (raw,isolated)])
            refpower=np.abs(rfft(track[a:m+off+round(.021*rate)],axis=0))**2
            spectrum=refpower.sum(axis=1)
            if np.sum(spectrum)**2<8*np.sum(spectrum**2):
                continue
            pairs=[]
            for width in (.011,.021):
                b=m+off+round(width*rate)
                ref=track[a:b]
                pairs.append(_mapmany(stack[:,:len(ref)+2*reach],ref,reach,rate).reshape(2,len(neigh),4))
            checks=np.stack(pairs,axis=0).transpose(2,0,1,3)
            valid=(np.ptp(checks[:,:,:,0],axis=(1,2)) <= max(1,round(.00006*rate)))
            valid &= np.min(checks[:,:,:,1],axis=(1,2))>=.22
            valid &= np.min(checks[:,:,:,2],axis=(1,2))>=.08
            valid &= np.min(checks[:,:,:,3],axis=(1,2))>=6
            for ix in np.flatnonzero(valid):
                proof=checks[ix]
                pos=off+int(round(np.median(proof[:,:,0])))
                if abs(pos)>window:continue
                n=neigh[ix]
                # Require a local rise in projected energy before accepting a matching tail.
                w=round(.011*rate)
                ref=track[off+m:off+m+w]
                for lane in (raw[n],isolated[n]):
                    body=lane[pos+m:pos+m+w]
                    pre=lane[pos+m-w:pos+m]
                    xcorr=np.sum(ref*body)
                    if xcorr<=0 or xcorr<2.5*abs(np.sum(ref*pre)) or np.mean(body**2)<2.5e-7:
                        break
                else:
                    hits[int(indices[n])].append(dict(offset=pos,peer=int(indices[idx]),
                        corr=float(proof[:,:,1].min()),margin=float(proof[:,:,2].min()),
                        zscore=float(proof[:,:,3].min()),rise=contrast,level=level))
    return hits

def _families(z,x,ticks,accepted,rate,start,band,view="stereo", *, beats_per_bar=4):
    pad=round(.125*rate)
    window=min(round(.062*rate),int(.44*min(np.diff(ticks))))
    out={}
    for phase in range(4):
        indices=np.arange(phase,len(ticks),4,dtype=int)
        idx=indices[(ticks[indices]-start>=pad)&(ticks[indices]-start+pad<=len(x))]
        if len(idx)<4 or all(accepted[idx]):continue
        patches=[]
        for a,zero in ((z,0),(x,start)):
            frames=ticks[idx]-zero
            b=np.stack([a[i-pad:i+pad]for i in frames])
            if view=="mid": b=b.mean(axis=2,keepdims=True)
            if view=="side": b=np.diff(b,axis=2)*.5
            patches.append(sosfiltfilt(_sos(rate,*band),b,axis=1))
        out.update(_family(*patches,idx,~accepted[idx],window,rate, beats_per_bar=beats_per_bar))
    return out

def _coherent(group,rate, *, beats_per_bar=4):
    """Each other bar can support the estimate only once, across all channels."""
    votes=[]
    for entry in group:
        near=[r for r in group if abs(r["offset"]-entry["offset"])<=.0007*rate]
        support={}
        for r in sorted(near,key=lambda q:q["corr"]):
            support[r["peer"]//(4 * beats_per_bar)]=r
        if len(support)<2:
            continue
        # Count independent bars first. Rank nearby alternatives by the
        # combined strength of their strongest observation per bar.
        values=list(support.values())
        weight=sum(v["corr"] for v in values)
        votes.append((len(values),weight,values))
    if not votes:
        return None
    count,weight,hits=max(votes,key=lambda v:v[:2])
    at=np.median([r["offset"]for r in hits])
    for n,score,other in votes:
        if n>=.8*count and score>=.8*weight:
            second=np.median([r["offset"]for r in other])
            if abs(at-second)>.006*rate:
                return None
    # Select a measured position. No fabricated average or projected pulse.
    winner=min(hits,key=lambda h:(abs(h["offset"]-at),-h["corr"]))
    return dict(offset=winner["offset"],method="band_repeat",peers=count,proof=hits)

def _gather(z,x,ticks,accepted,rate,start, *, beats_per_bar=4):
    motifs=defaultdict(list)
    for lo,hi in [(4000,8000),(1500,4000),(8000,16000)]:
        if lo>=rate*.4:continue
        band=(lo,min(hi,rate*.45))
        for view in ('stereo','mid','side'):
            hits=_families(z,x,ticks,accepted,rate,start,band,view, beats_per_bar=beats_per_bar)
            for idx,entries in hits.items():
                motifs[idx].extend(dict(r,band=band,view=view) for r in entries)
    return motifs

def recover_families(source, drums, observations, rate, *, drum_start=0, beats_per_bar=4,
                     fast=False):
    """Recover high-frequency arrivals using held-out stereo and drum data.

    The reference is a rising and then decaying pulse in another bar.
    A candidate must have the same lag in four searches, with a unique
    peak, a local attack and a second witness from a different bar.
    Only unobserved cells are eligible. Never infer an onset by phase.
    """
    if beats_per_bar not in (3, 4) or not isinstance(beats_per_bar, (int, np.integer)):
        raise ValueError("Expected 3 or 4 quarters per bar")
    result=deepcopy(observations)
    ticks=np.asarray([r["guide"] for r in result])
    if (not isinstance(rate,(int,np.integer)) or not 16000<=rate<=192000
            or not isinstance(drum_start,(int,np.integer)) or drum_start<0
            or source.ndim!=2 or drums.ndim!=2 or source.shape[1]!=2 or drums.shape[1]!=2
            or len(drums)+drum_start>len(source)
            or any(a.dtype.kind!="f" or not np.isfinite(a).all() for a in (source,drums))
            or ticks.dtype.kind not in "iu" or len(ticks)<4 or len(ticks)%4
            or any(r["slot"]!=i for i,r in enumerate(result))
            or ticks[0]<drum_start or ticks[-1]>=len(drums)+drum_start
            or np.any(np.diff(ticks.astype(np.int64))<rate*(.06 if fast else .09))):
        raise ValueError("Inconsistent beat evidence for repeat search")
    ticks=ticks.astype(np.int64)
    accepted=np.array([r['event'] is not None or bool(r.get('clipped') or
                       r.get('locked') or r.get('manual')) for r in result])
    if accepted.all() or len(ticks)<=32:
        return result
    # Limit work to short overlapping spans of bars on long tracks.
    block = 64 * beats_per_bar
    for begin in range(0,len(ticks),block):
        lo=max(0,begin-block//4)
        hi=min(len(ticks),begin+block+block//4)
        selected=accepted[lo:hi].copy()
        selected[:begin-lo]=True
        selected[begin-lo+block:]=True
        groups=_gather(source,drums,ticks[lo:hi],selected,rate,drum_start, beats_per_bar=beats_per_bar)
        for i,group in groups.items():
            for match in group:
                match['peer']+=lo
            event=_coherent(group,rate, beats_per_bar=beats_per_bar)
            if event:
                row=result[lo+i]
                assert row["event"]is None
                row.update(frame=int(row["guide"]+event["offset"]),
                           event=event,reason=event["method"])
    return result
