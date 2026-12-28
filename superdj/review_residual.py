"""Search unresolved divisions at a second time scale, on real audio only."""
from copy import deepcopy

import numpy as np
from scipy.signal import sosfiltfilt

from .review_companions import _fast_edges
from .review_witness import _sos, support, masked_support
from .source_deck_fronts import _match


def _strong_pair(a, b, rate):
    matches = support(a, b, rate)
    if len(matches) < 2:
        used = {m["band"] for m in matches}
        matches += [m for m in masked_support(a,b,rate) if m["band"] not in used]
    return matches


def _proposals(pcm, estimate, rate, radius):
    """Search overlapping windows instead of clipping an early/late edge."""
    ms = rate / 1000
    mid = len(pcm)//2
    pad = round(90 * ms)
    for shift in (-42, -21, 0, 21, 42):
        local = mid + round(shift*ms)
        groups = [_fast_edges(x[local-pad:local+pad],rate) for x in (pcm,estimate)]
        for e in groups[0]:
            offset = int(local + e["offset"] - mid)
            if abs(offset) >= radius:
                continue
            views = [[u for u in group if abs(u['offset']-e['offset']) <= .35*ms]
                     for group in groups]
            if not all(len({u["view"] for u in v}) >= 2 for v in views):
                continue
            yield dict(offset=offset, raw_db=e["strength"],
                       layer_db=max(u["strength"] for u in views[1]))


def _band_features(stereo, layer, rate, band):
    """Measure level, rise over the preceding bed and subsequent decay."""
    ms, mid = rate/1000, len(layer)//2
    is_high = band[0] >= 2000
    rows = []
    for x in (stereo, layer):
        y = sosfiltfilt(_sos(rate,*band),x,axis=0)
        def db(start, end):
            a,b = mid+round(start*ms), mid+round(end*ms)
            return float(10*np.log10(1e-12 + np.mean(y[a:b]**2)))
        head = db(0,12 if is_high else 6)
        pre = db(-12 if is_high else -8,-1)
        tail = db(20,40) if is_high else db(9,16)
        rows.append(dict(rise=head-pre,level=head,decay=head-tail))
    return rows


def _echo_proof(source, drums, c, rate, previous, drum_start):
    """Require two earlier verified beats or subdivisions, not interpolated timing.

    Fading echoes may be confined to one bar. Test a fresh transient at c
    against each earlier percussive attack on both raw and separated waveforms.
    """
    pad = round(rate*.05)
    reach = round(rate*.010)
    lead, tail = round(.002*rate), round(.018*rate)
    proof = []
    for peer in previous:
        if peer.get("event") is None or peer["reason"] in ("short_repeat", "bright_attack"):
            continue
        origin = peer["frame"]
        if origin-drum_start < pad or c-origin < pad:
            continue
        evidence = []
        for band in ((420,2300),(2200,min(6000,.45*rate))):
            rows = []
            for x,start in ((source,0),(drums,drum_start)):
                ref,local = (sosfiltfilt(_sos(rate,*band),x[p-start-pad:p-start+pad], axis=0)
                             for p in (origin,c))
                span = local[pad-lead-reach:pad+tail+reach]
                point,corr,other = _match(span,ref[pad-lead:pad+tail],round(.001*rate))
                rows.append([int(point-reach),float(corr),float(corr-other)])
            evidence.append(rows)
        check = np.asarray(evidence)
        if (np.ptp(check[:,:,0]) > max(2,round(.0001*rate))
                or np.max(np.abs(check[:,:,0])) > .0012*rate
                or check[0,:,1].min() < .75 or check[0,:,2].min() < .12
                or check[1,:,1].min() < .32 or check[1,:,2].min() < .065):
            continue
        proof.append(dict(peer=peer["slot"],windows=evidence))
    return proof


def recover_short_rises(source, drums, observations, rate, *, drum_start=0, fast=False):
    """Recover dual-band high arrivals and local decaying percussion.

    Never overwrite existing attacks, assign a grid value to a missing frame
    or let newly detected events certify each other. Ties are resolved by
    the first true rise of the same event. Ambiguous distant hits stay open.
    """
    result = deepcopy(observations)
    if (not isinstance(rate,(int,np.integer)) or not 16000 <= rate <= 192000
            or not isinstance(drum_start,(int,np.integer)) or drum_start < 0
            or drum_start+len(drums) > len(source)
            or any(x.ndim != 2 or x.shape[1] != 2 or x.dtype.kind != 'f'
                   or not np.isfinite(x).all() for x in (source, drums))):
        raise ValueError("Invalid source or time base")
    q = np.array([r["guide"] for r in result])
    if (len(q)<4 or len(q)%4 or q.dtype.kind not in "iu" or q[0]<drum_start
            or q[-1] >= len(drums)+drum_start
            or np.any(np.diff(q.astype(np.int64)) < (.06 if fast else .09)*rate)
            or any(r["slot"] != t for t,r in enumerate(result))):
        raise ValueError("Invalid event clock")
    pad, half = round(.15*rate),round(.050*rate)
    for t,r in enumerate(result):
        if r["event"] is not None or r.get('clipped') or r.get('locked') or r.get('manual'):
            continue
        k = int(q[t])
        p = k-drum_start
        if p < pad or p+pad > len(drums):
            continue
        stride = min(np.diff(q[max(0,t-1):t+2]))
        reach = min(.44*stride,.058*rate)
        a,b = source[k-pad:k+pad],drums[p-pad:p+pad]
        proposals = sorted(_proposals(a,b,rate,reach),key=lambda x:x["offset"])
        hits = []
        for candidate in proposals:
            off = candidate["offset"]
            if any(abs(h["offset"]-off) < .001*rate for h in hits):
                continue
            f = pad+off
            x,y = a[f-half:f+half],b[f-half:f+half]
            matches = _strong_pair(x,y,rate)
            if len(matches) < 2:
                continue
            high = _band_features(x,y,rate,(2800,min(.45*rate,16000)))
            if (high[0]["rise"] >= 6 and high[1]["rise"] >= 10
                    and min(s["level"] for s in high) >= -40
                    and abs(high[0]["level"]-high[1]["level"]) < 5
                    and any(m["band"] >= 2200 for m in matches)):
                hits.append(dict(candidate,method="bright_attack",matches=matches,high=high))
                continue
            mid = _band_features(x,y,rate,(450,2300))
            if (min(m["level"] for m in mid) < -45 or min(m["rise"] for m in mid) < 8
                    or min(m["decay"] for m in mid) < 5):
                continue
            proof = _echo_proof(source,drums,k+off,rate,observations[max(t-8,0):t],drum_start)
            if len(proof)>=2:
                hits.append(dict(candidate,method="short_repeat",matches=matches,mid=mid,proof=proof))
        if hits and hits[-1]["offset"]-hits[0]["offset"] < .008*rate:
            hit = hits[0]
            r.update(frame=k+hit["offset"],reason=hit["method"],event=hit)
    return result
