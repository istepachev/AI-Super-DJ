"""Refine confirmed drum landmarks. Never backfill an unobserved slot."""
from copy import deepcopy

import numpy as np
from .review_percussion import _repeated_events, direct, decisive
from .review_witness import support


def _recurring_cores(source, drums, ticks, rate, drum_start, *, beats_per_bar=4):
    """Two cross-bar searches must separately locate the same transient.

    Beat phase is a veto against cycle slips. Never put the median on
    the clock in place of an actual observation.
    """
    valid = np.flatnonzero((ticks - drum_start >= rate*.100)
                           & (ticks - drum_start + rate*.100 <= len(drums)))
    if len(valid) < 13:
        return {}
    a = _repeated_events(source, ticks[valid], rate, beat_indices=valid, beats_per_bar=beats_per_bar)
    b = _repeated_events(drums, ticks[valid]-drum_start, rate, beat_indices=valid, beats_per_bar=beats_per_bar)
    points = {int(valid[k]): (a[k], b[k]) for k in a.keys() & b.keys()
              if abs(a[k]['offset']-b[k]['offset']) <= rate*.0005}
    found = {}
    for i, (raw, isolated) in points.items():
        peers = [r['offset'] for j,(r,_) in points.items() if i//beats_per_bar!=j//beats_per_bar]
        if len(peers) < 8:
            continue
        offset = raw["offset"]
        aligned = [p for p in peers if abs(p-offset) <= rate*.00075]
        if len(aligned) < max(8,.65*len(peers)):
            continue
        found[4*i] = dict(method="dual_repeat",offset=offset,
                          peer_count=len(aligned),source=raw,isolated=isolated)
    return found


def _earlier(raw, isolated, anchor, rate):
    """Test a sharp precursor well outside the uncertainty of the main rise."""
    a,b = raw.get("candidates",[]),isolated.get("candidates",[])
    for first in sorted(a,key=lambda h:h["offset"]):
        offset = first["offset"]
        if (first["strength"]<12 or (first["bands"]<3 and first["strength"]<25)
                or first["level_db"] < -42
                or not .008*rate <= anchor-offset <= .020*rate):
            continue
        paired = next((q for q in b if abs(q["offset"]-offset)<rate*.0005
                       and q["strength"]>=15 and (q["bands"]>=3 or q["strength"]>=25)),None)
        if paired:
            return dict(method="earlier_edge",offset=offset,source=first,isolated=paired)


def _clipped_peak(drums, center, previous, rate, spacing):
    """Detect a local maximum clipped by the edge of a search interval."""
    reach = min(round(.062*rate), int(.44*spacing))
    radius = round(.120*rate)
    if reach<=.035*rate or center<radius or center+radius>len(drums):
        return
    hits = direct(drums[center-radius:center+radius],rate,reach)
    hit = decisive(hits,rate)
    if (hit and abs(hit["offset"])>.035*rate and
            abs(hit["offset"]-previous)<=.015*rate):
        return dict(method="extended_edge",offset=hit["offset"],isolated=hit)


def refine_events(source, drums, raw, percussion, observations, rate, *, drum_start=0, beats_per_bar=4):
    """Use the percussion and master waveforms together for close neighbours."""
    if beats_per_bar not in (3, 4) or not isinstance(beats_per_bar, (int, np.integer)):
        raise ValueError("Expected 3 or 4 quarters per bar")
    result = deepcopy(observations)
    ticks = np.array([r['guide'] for r in result],dtype=int)
    if (len(raw)!=len(ticks) or len(percussion)!=len(ticks) or len(ticks)%4
            or len(ticks)<4 or np.any(np.diff(ticks)<rate*.09)):
        raise ValueError("Invalid refinement clock")
    cores = _recurring_cores(source,drums,ticks[::4],rate,drum_start, beats_per_bar=beats_per_bar)
    width=round(.050*rate)
    for i,obs in enumerate(result):
        if raw[i]["guide"] != obs["guide"] or percussion[i]["guide"]+drum_start != obs["guide"]:
            raise ValueError("Mismatched evidence during refinement")
        event = obs["event"]
        if not event or event["method"]=="sweep":
            continue
        q = obs["guide"]
        old = event["offset"]
        proposals = []
        if i in cores:
            proposals.append(cores[i])
        if i%4 == 0:
            prior = proposals[0]["offset"] if proposals else old
            first = _earlier(raw[i],percussion[i],prior,rate)
            if first:
                proposals.insert(0,first)
        elif event["method"]=="common_edge":
            # Very short onsets can precede the first rise of the body.
            # Require two independent high-contrast edges on both signals.
            for a in raw[i].get("candidates",[]):
                if (a["strength"]<18 or a["rise_db"]<12 or
                        not .001*rate < old-a["offset"] < .006*rate):
                    continue
                witnesses = [b for b in percussion[i].get("candidates",[])
                             if abs(b["offset"]-a["offset"])<=.0003*rate and
                             b["strength"]>=12 and b["rise_db"]>=10]
                if len({w["view"] for w in witnesses})>=2:
                    proposals.append(dict(method="short_edge",offset=a["offset"],
                                           source=a,isolated=witnesses[0]))
                    break
        elif abs(old)>.030*rate:
            gap=min(q-ticks[i-1],ticks[i+1]-q if i+1<len(ticks) else q-ticks[i-1])
            extended = _clipped_peak(drums,q-drum_start,old,rate,gap)
            if extended:
                proposals.append(extended)
        for proposed in proposals:
            offset=proposed["offset"]
            if abs(offset-old)<.00075*rate:
                break
            c=q+offset
            k=c-drum_start
            if k<width or k+width>len(drums):
                continue
            matches=support(source[c-width:c+width],drums[k-width:k+width],rate)
            if len(matches)<2:
                continue
            obs.update(event=dict(proposed,matches=matches,original=event),
                       frame=c,reason=proposed["method"])
            break
    return result
