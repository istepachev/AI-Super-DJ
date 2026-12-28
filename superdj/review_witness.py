"""Adjudicate source transients using a separate percussion estimate.

The separated estimate is evidence only. Never mix it into the review.
All accepted frames must refer back to physical samples of the source.
"""
from functools import lru_cache

import numpy as np
from scipy.signal import butter, sosfiltfilt
from .source_deck_fronts import _match
from .percussion_grid import _edges, _sweep


@lru_cache(maxsize=16)
def _sos(rate, lo, hi):
    return butter(3,(lo,min(.46*rate,hi)),fs=rate,btype='bandpass',output='sos')


def _bands(rate):
    return [(140,480),(480,2200),(2200,min(6200,.30*rate)),
            (min(6200,.30*rate),min(15500,.45*rate))]


def _align(source, reference, rate, lo, hi):
    """Search without forcing zero lag. Require agreement at two durations."""
    ms = rate/1000.
    middle = len(source)//2
    x,y = [sosfiltfilt(_sos(rate,lo,hi),a,axis=0) for a in (source,reference)]
    reach, pre = round(14*ms),round(2*ms)
    found = []
    for duration in (9,16):
        length = round(duration*ms)
        ref = y[middle-pre:middle+length]
        if np.mean(ref**2) < 1.e-9:
            return
        span = x[middle-pre-reach:middle+length+reach]
        p,c,b = _match(span,ref,round(1.25*ms))
        found.append((p-reach,c,c-b))
    (a,c1,g1),(b,c2,g2) = found
    if max(abs(a),abs(b))>round(.25*ms) or abs(a-b)>round(.1*ms):
        return
    return dict(band=lo,lag=round((a+b)/2),corr=min(c1,c2),gap=min(g1,g2))


def support(source, reference, rate):
    matches=[]
    for low,high in _bands(rate):
        hit=_align(source,reference,rate,low,high)
        if hit is not None and hit['corr']>=.65 and hit['gap']>=.12:
            matches.append(hit)
    return matches

def masked_support(source, reference, rate):
    """Test independent centre/side projections if stereo evidence is weak.

    Keep the same two-duration and lag tests, count each pass-band only
    once and require two different bands. Never count a gain-scaled copy
    of one channel as additional evidence.
    """
    result=[]
    for low,high in _bands(rate):
        candidates=[]
        for side in ("mid","side"):
            signals=[a.mean(1,keepdims=True) if side=="mid" else
                     .5*np.diff(a,axis=1) for a in (source,reference)]
            q=_align(*signals,rate,low,high)
            if q and q["corr"]>=.65 and q["gap"]>=.12:
                candidates.append(dict(q,view=side))
        if candidates:
            result.append(max(candidates,key=lambda x:x["corr"]))
    return result


def _body(source, drums, rate):
    """A soft kick needs a rising envelope and falling pitch, even in isolation."""
    ms = rate/1000
    src, ref = [sosfiltfilt(_sos(rate,28,200),x,axis=0)for x in (source,drums)]
    m = len(source)//2
    body = ref[m-round(36*ms):m+round(82*ms)]
    power = np.mean(body**2,axis=1)
    cs = np.r_[0., np.cumsum(power)]
    w=round(3*ms)
    level=(cs[w:]-cs[:-w])/w
    peak = max(level)
    if peak < .0001 or np.mean(level[:round(10*ms)]) > peak*.008:
        return
    active=np.flatnonzero(level >= peak*.01)
    if not len(active):
        return
    at = int(active[0])+w//2-round(36*ms)
    if abs(at) >= 35*ms:
        return
    # Qualify the shape on a re-centred asymmetric neighborhood, so
    # late soft beats are not declared to be absent at the search limit.
    half = round(82*ms)
    window = ref[m+at-half:m+at+half]
    sweep = _sweep(window,rate)
    if sweep is None:
        return
    latencies=[]
    if at+106*ms>m:
        return
    for width in (62,84):
        reach=round(22*ms)
        begin,end=m+at-round(4*ms),m+at+round(width*ms)
        lag,c,second=_match(src[begin-reach:end+reach],ref[begin:end],round(2.5*ms))
        if abs(lag-reach)>.50*ms or c<.88 or c-second<.2:
            return
        latencies.append((lag-reach,c,c-second))
    if abs(latencies[0][0]-latencies[1][0])>.35*ms:
        return
    lag=int(round(np.mean([e[0] for e in latencies])))
    return dict(method="sweep",offset=at+lag,latencies=latencies,sweep=sweep)

def _shared_edges(source, drums, rate):
    center = len(source)//2
    reach=round(.035*rate)
    observations=[]
    for lo,hi in _bands(rate):
        a,b = [_edges(sosfiltfilt(_sos(rate,lo,hi),x,axis=0),
                      rate,reach,lo<500) for x in (source,drums)]
        for frame,contrast,power in a:
            for n,rise,level in b:
                if (abs(frame-n)<=.0004*rate and min(level,power)>1e-6
                        and max(contrast,rise)>5):
                    observations.append(dict(offset=int(frame-center),band=lo,
                                             gain_db=float(10*np.log10(min(contrast,rise))),
                                             power_db=float(10*np.log10(min(power,level)))))
    return sorted(observations,key=lambda a:a["offset"])


def _transient(source,drums,rate):
    """Look for masked attacks repeated in two scales of both recordings."""
    hits=_shared_edges(source,drums,rate)
    for a in hits:
        local=[b for b in hits if abs(a["offset"]-b["offset"])<=.0008*rate]
        if len(set(e["band"] for e in local))>=2:
            return dict(method="common_edge",offset=a["offset"],peers=local)
        # Some midrange percussion starts with a short burst then a second
        # one in the same narrow band. Both change points must be real.
        peers=[b for b in hits if b["band"]==a["band"] and
               .002*rate<=b["offset"]-a["offset"]<=.012*rate and
               min(a["power_db"],b["power_db"])>=-42]
        if peers:
            return dict(method="paired_edge",offset=a["offset"],peers=[a,peers[0]])


def _validate_row(raw, percussive):
    if (type(raw.get("slot")) is not int or raw["slot"]!=percussive["slot"] or
            not isinstance(raw["guide"],(int,np.integer)) or
            not isinstance(percussive["guide"],(int,np.integer))):
        raise ValueError("Inconsistent event clocks")
    for row in [raw,percussive]:
        e=row.get("event")
        if e and (row["guide"]+e["offset"]!=row["frame"] or
                  e["method"] not in ("multiband","recurrent","stereo_rise")):
            raise ValueError("Invalid raw observation")


def fuse_observations(source, drums, raw, percussive, rate, *, drum_start=0, fast=False):
    """Require an aligned microphone waveform behind every drum-layer time.

    Both sets of observations must have been measured on the supplied arrays.
    For an estimated drum track with a shorter leading handle, drum_start
    is the sample of the recording where its analysis window begins.
    """
    if (len(raw)!=len(percussive) or not len(raw) or len(raw)%4 or
            not isinstance(rate,(int,np.integer)) or not 16000<=rate<=192000 or
            not isinstance(drum_start,(int,np.integer)) or drum_start<0 or
            drum_start+len(drums)>len(source)):
        raise ValueError("Incompatible analysis inputs")
    for audio in (source,drums):
        if (audio.ndim!=2 or audio.shape[1]!=2 or audio.dtype.kind!="f"
                or not np.isfinite(audio).all()):
            raise ValueError("Need finite stereo audio")
    half=round(.150*rate)
    reach = round(.035*rate)
    if fast:
        spacing = min(int(y["guide"])-int(x["guide"]) for x,y in zip(raw,raw[1:]))
        reach = min(reach, int(.42*spacing))
    span=round(.050*rate)
    out=[]
    for i,(r,d) in enumerate(zip(raw,percussive)):
        _validate_row(r,d)
        c=r["guide"]
        k=d["guide"]
        if (c!=k+drum_start or i!=r["slot"] or
                (i>0 and int(c)-int(raw[i-1]["guide"])<(.06 if fast else .09)*rate)):
            raise ValueError("Analysis positions disagree")
        row=dict(slot=i,guide=c,event=None,reason="boundary")
        out.append(row)
        if r.get("reason") == "not_examined" or d.get("reason") == "not_examined":
            row["reason"] = "not_examined"
            continue
        if k<half or k+half>len(drums):
            continue
        a,b=source[c-half:c+half],drums[k-half:k+half]
        end = reach if fast else round(.066*rate)
        energy=b[half-reach:half+end].astype(float)**2
        w=round(rate*.001)
        peak=np.mean(energy[:len(energy)//w*w].reshape(-1,w*2),axis=1).max()
        row["drum_peak_db"]=float(10*np.log10(max(1e-14,peak)))
        if peak<10**(-4.2):
            row["reason"]="low_drum_energy"
            continue
        q=d.get("event")
        chosen=None
        if q:
            delta=int(q["offset"])
            if abs(delta)>.035*rate:
                raise ValueError("Observation outside its source cell")
            at=half+delta
            matched=support(a[at-span:at+span],b[at-span:at+span],rate)
            same=bool(r.get("event")) and abs(r["event"]["offset"]-delta)<.0008*rate
            if len(matched)<2 and not same:
                other=masked_support(a[at-span:at+span],b[at-span:at+span],rate)
                used={m["band"] for m in matched}
                matched.extend(m for m in other if m["band"] not in used)
            if len(matched)>=2 or (same and matched):
                latency=int(round(np.median([u["lag"]for u in matched])))
                chosen=dict(method=q["method"],offset=delta+latency,
                            raw_agreement=same,matches=matched)
        if chosen is None:
            e=_transient(a[half-span:half+span],b[half-span:half+span],rate)
            if e:
                at=half+e["offset"]
                matched=support(a[at-span:at+span],b[at-span:at+span],rate)
                if len(matched)>=2:
                    chosen=dict(e,matches=matched)
        if peak>.0001 and (chosen is None or (i%4==0 and not r.get('event'))):
            # If no broad-band onset is visible in the recording, prefer
            # a supported descending kick to a click inside that kick.
            pulse = _body(a,b,rate)
            if pulse:
                chosen = pulse
        if chosen and (not fast or abs(chosen["offset"]) < reach):
            # A zero-phase filter can precede the first physical sample.
            # Only update a point inside *joint* digital silence.
            at = half + chosen["offset"]
            if not a[at].any() and not b[at].any():
                from .pulse_audit import _edge
                stop = min(half+reach, at+round(.004*rate)+1)
                left = _edge(a, rate, at, stop)
                right = _edge(b, rate, at, stop)
                if len(left) == 1 and left == right:
                    chosen = dict(chosen, filtered_offset=chosen["offset"],
                                  offset=left[0]-half, physical_start=True)
            row.update(event=chosen,reason=chosen["method"],frame=c+chosen["offset"])
        else:
            row["reason"]="no_verified_rise"
    return out
