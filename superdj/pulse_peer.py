"""Cross-check competing onset times against another bar of the original.

A second estimator on the same samples is not an extra separation vote.
Return a separate diagnostic for the witnessed front, never change the
majority, playback anchors, or the measurements that disagreed.
"""
from numbers import Integral

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .pulse_consensus import context_consensus
from .pulse_spatial import source_fronts
from .source_deck_fronts import _match


def _direct(x, grid, rate, useful):
    """Stable abrupt rises only. Trials shift the search, not the sound."""
    move = round(.003875*rate)
    if grid[0] < move or grid[-1]+move >= len(x):
        return {}
    probes = [source_fronts(x, grid+d, rate, mask=useful, full=False)
              for d in (-move,0,move)]
    result = {}
    for i in np.flatnonzero(useful):
        items = [rows[i] for rows in probes]
        if any(r["reason"] not in ("noise","impulse","isolated_step","step")
               or r.get("evidence",{}).get("band") != "slope" for r in items):
            continue
        stamps = [r["frame"] for r in items]
        if np.ptp(stamps)*1.e6 > 100*rate:
            continue
        at = stamps[1]
        h = round(.001*rate)
        v = np.diff(x[at-2*h-1:at+h].astype(float), axis=0)
        if np.mean(v[2*h:]**2) < max(1.e-7, 12*np.mean(v[:2*h]**2)):
            continue
        result[int(i)] = at
    return result


def _match_peer(x, at, guide, reach, rate, filters):
    pad = round(.134*rate)
    if min(at,guide) < pad or max(at,guide)+pad > len(x):
        return None
    samples = np.stack([x[q-pad:q+pad] for q in (at, guide)])
    proof = []
    for sos in filters:
        ref, target = sosfiltfilt(sos,samples,axis=1)
        for start,end in ((-.001,.012),(-.003,.029),(.001,.043)):
            left, right = pad+round(start*rate), pad+round(end*rate)
            fragment = ref[left:right]
            if np.mean(fragment**2) < 1.e-8:
                return None
            window = target[left-reach:right+reach]
            pos, corr, rival = _match(window, fragment, round(.001*rate))
            if (not 0 < pos < 2*reach or not np.isfinite([corr,rival]).all()
                    or corr < .70 or corr-rival < .15):
                return None
            proof.append((int(guide+pos-reach), float(corr), float(corr-rival)))
    if np.ptp([r[0] for r in proof])*1e6 > 100*rate:
        return None
    return dict(frames=[r[0] for r in proof], correlation=min(r[1] for r in proof),
                margin=min(r[2] for r in proof))


def inspect_recurrences(source, passes, rate, *, origin=0, beats_per_bar=4):
    """Witness disputed attacks via a strictly supported peer in another bar.

    The caller must pass the source from the stated crop. Require at least
    two actual drum observations on this beat and four on another one,
    independent steep edges, and six unique alignments of the raw stereo.
    """
    if not isinstance(origin, Integral) or origin < 0:
        raise ValueError("Invalid source origin")
    stable = context_consensus(passes,rate,beats_per_bar=beats_per_bar,max_span_us=250)
    origin = int(origin)
    g = np.array([s["guide"] for s in stable],dtype=np.int64)-origin
    from .review_percussion import _check_inputs
    _check_inputs(source,g,rate,fast=True)
    protected = {j for p in passes for j,v in enumerate(p["rows"])
                 if v.get("locked") or v.get("manual") or v.get("clipped")}
    strong = {i for i,r in enumerate(stable) if i not in protected and r["votes"] >= 4}
    needed = {i for i,r in enumerate(stable) if i not in protected
              and r["frame"] is None and r["observed"] >= 2}
    bar = 4*beats_per_bar
    # Look up to eight bars away, at exactly the same metric position.
    refs = {i: [j for j in range(i-8*bar,i+8*bar+1,bar) if j in strong]
            for i in sorted(needed)}
    indices = set()
    for i, labels in refs.items():
        if labels:
            indices.update([i,*labels])
    result = dict(checked=len(needed), evidence=[], scope="Independent repeat evidence only")
    if not indices:
        return result
    raw = _direct(source, g, rate, np.array([i in indices for i in range(len(g))]))
    limit = (rate*250)//1_000_000
    filters = [butter(3,band,fs=rate,output="sos",btype="bandpass")
               for band in ((600,2400),(2800,min(16000,.44*rate)))]
    for i, labels in refs.items():
        if not labels or i not in raw:
            continue
        at = raw[i]+origin
        support = [f for f in stable[i]["frames"] if abs(f-at) <= limit]
        if len(support) < 2 or np.ptp(support) > limit:
            continue
        reach = min(round(.048*rate),int(min(np.diff(g[max(i-1,0):i+2]))-1)//2)
        proofs = []
        for j in labels:
            frame = stable[j]["frame"]
            if j not in raw or abs(frame-origin-raw[j]) > limit:
                continue
            proof = _match_peer(source,frame-origin,int(g[i]),reach,rate,filters)
            if proof is not None:
                proof.update(slot=j,observed=frame,stereo=raw[j]+origin)
                proof["frames"] = [q+origin for q in proof["frames"]]
                proofs.append(proof)
        if not proofs:
            continue
        matches = [q for p in proofs for q in p["frames"]]
        if np.ptp([at,*matches,*support]) > limit:
            continue
        # The proposed position itself must have been measured by the drum
        # detector. Search coordinates are never used as timing estimates.
        frame = min(support,key=lambda f: (sum(abs(f-z) for z in matches), abs(f-at)))
        result["evidence"].append(dict(slot=i, guide=stable[i]["guide"], frame=int(frame),
                                       source_onset=at, observed=support, peers=proofs,
                                       spread_us=float(np.ptp([at,*matches,*support]))*1e6/rate))
    return result
