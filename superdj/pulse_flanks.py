"""Reacquire attacks near the edges of a sixteenth-note search cell.

The original short-window detectors need pre-roll and a decay. A loud kick
already underway at the beginning of that window can be missed, even while
all the adjacent beats have strong evidence. Move the *analysis* window,
never the audio, the beat clock or the previous observations.
"""
from copy import deepcopy

import numpy as np

from .pulse_audit import _edge, _dual_rise, _cross_check
from .review_percussion import _check_inputs, decisive, direct
from .review_witness import _body


def _digital(a, b, centre, left, right, rate):
    edges = [_edge(x, rate, centre+left, centre+right+1) for x in (a, b)]
    if len(edges[0]) != 1 or edges[0] != edges[1]:
        return
    point = dict(reason="digital_start", frame=edges[0][0], guide=centre)
    return _dual_rise(a, b, point, point, 0, rate)



def _joint_edge(a,b,centre,lo,hi,rate):
    """Test a shared break on both stereo signals, including a tonal bed."""
    from .pulse_edges import _edge as predict, _residual
    handle = round(.010*rate)
    look = round(.002*rate)
    left,right = centre+lo-look,centre+hi+1+look
    x,y = [s[left-handle:right+handle] for s in (a,b)]
    common = predict((x,_residual(x,rate)),(y,_residual(y,rate)),
                     handle,len(x)-handle,rate,0,reject_falls=True)
    if common is None:
        return
    at,ratio,corr = common
    frame = lo-look+at-handle
    if not lo <= frame <= hi:
        return
    # A key change can also have a sharp discontinuity. A new percussive
    # landmark must decay in the drum layer, not just in the source.
    p = centre+frame
    early = b[p:p+round(.008*rate)]
    late = b[p+round(.021*rate):p+round(.033*rate)]
    if np.mean(early**2) < max(1.e-6,3*np.mean(late**2)):
        return
    return dict(method="joint_break", offset=frame, prediction_ratio=ratio,
                stereo_correlation=corr)

def _energy_change(b, lo, hi, rate):
    hop = round(.002*rate)
    y = b[lo-6*hop:hi+8*hop].astype(float)
    block = len(y)//hop
    level = np.mean(y[:block*hop].reshape(block, -1)**2, axis=1)
    if level.max() < 10**(-4.2):
        return False
    # Only a computational prefilter. A returning sustained tone still has
    # to pass the full two-window sweep or transient tests below.
    if np.any(level[5:] > 3*level[:-5]):
        return True
    slope = np.diff(y, axis=0, prepend=y[:1])
    upper = np.mean(slope[:block*hop].reshape(block, -1)**2, axis=1)
    return bool(np.any(upper[5:] > 6*upper[:-5]))


def _transient(a, b, centre, shifts, rate):
    radius, reach = round(.1*rate), round(.032*rate)
    frames = []
    for search in shifts:
        pos = centre+search
        evidence = decisive(direct(b[pos-radius:pos+radius], rate, reach), rate)
        if evidence is None:
            return
        frames.append(int(search+evidence["offset"]))
    if abs(frames[0]-frames[1]) > max(1, round(.0001*rate)):
        return
    matches = _cross_check(a, b, centre+frames[0], 0, rate)
    if (len(matches) < 2 or
            np.ptp([m["lag"] for m in matches]) > max(1, round(.0001*rate))):
        return
    lag = int(round(np.median([m["lag"] for m in matches])))
    return dict(offset=frames[0]+lag, method="outer_transient", offsets=frames,
                matches=matches, centres=shifts)


def _descending(a, b, centre, shifts, rate):
    w = round(.15*rate)
    proof = []
    for shift in shifts:
        pos = centre+shift
        hit = _body(a[pos-w:pos+w], b[pos-w:pos+w], rate)
        if hit is None:
            return
        proof.append(dict(shift=shift, **hit))
    offsets = [int(p["offset"]+p["shift"]) for p in proof]
    if abs(offsets[0]-offsets[1]) <= max(1,round(.00025*rate)):
        return dict(offset=offsets[0], method="outer_sweep", offsets=offsets,
                    proof=proof)


def _side(a, b, centre, edge, rate):
    sign = -1 if edge < 0 else 1
    extent = abs(edge)
    inner = round(.019*rate)
    if extent <= inner:
        return
    lo,hi = sorted((centre+sign*inner,centre+edge))
    if not _energy_change(b,lo,hi,rate):
        return
    # Require the same measured attack after moving the context. Never use
    # the centre, a neighbour's offset or an extrapolation as its position.
    shifts = [sign*round(extent*f) for f in (.64,.84)]
    candidate = _descending(a, b, centre, shifts, rate)
    if candidate is None:
        candidate = _transient(a, b, centre, shifts, rate)
    # A filtered change can lead the physical attack by a few ms. Keep a
    # guard against misassigning a hit at (or beyond) the cell midpoint.
    # This guard does not apply to exact digital or causal observations.
    if candidate and inner <= sign*candidate["offset"] <= extent-round(.008*rate):
        return candidate


def recover_outer_hits(source, drums, rows, rate, *, drum_start=0):
    """Recover empty cells or corroborated breaks preceding a sweep body."""
    if (not isinstance(drum_start, (int,np.integer)) or drum_start < 0 or
            drum_start+len(drums) > len(source)):
        raise ValueError("Inconsistent stem position")
    q = _check_inputs(source, [r["guide"] for r in rows], rate, fast=True)
    _check_inputs(drums, q-drum_start, rate, fast=True)
    out = deepcopy(rows)
    pad = round(.218*rate)
    maximum = round(.073*rate)
    for slot,row in enumerate(out):
        pos = int(q[slot])
        if (slot != row["slot"] or (row.get("event") and
                row.get("frame") != pos+row["event"]["offset"])):
            raise ValueError("Inconsistent event clock")
        k = pos-drum_start
        if (row.get("clipped") or row.get("manual") or row.get("locked") or
                k < pad or k+pad > len(drums) or
                (row.get("event") and row["reason"] != "sweep")):
            continue
        # Open cell edges, including for irregular-tempo grids. Neither
        # neighbour can own the exact midpoint. Do not cross the guide.
        left = int(q[max(slot,1)]-q[max(0,slot-1)])
        right = int(q[min(len(q)-1,slot+1)]-q[min(len(q)-2,slot)])
        lo,hi = -min(maximum,(left-1)//2),min(maximum,(right-1)//2)
        a,b = source[pos-pad:pos+pad],drums[k-pad:k+pad]
        event = _digital(a,b,pad,lo,hi,rate)
        if row.get("frame") is not None:
            # The sweep detector can identify the bass body of a preceding
            # broadband hit. Keep its evidence and correct only a shared
            # physical break, never an ordinary fluctuation in the waveform.
            previous = row["frame"]-pos
            if (not event and row.get("reason") == "sweep" and
                    abs(previous) > .019*rate):
                event = _joint_edge(a,b,pad,lo,hi,rate)
            if event is None or not 0 < previous-event["offset"] <= .018*rate:
                continue
            event.update(prior_frame=row["frame"], prior=row["event"])
        if not event and _energy_change(b,pad+lo,pad+hi,rate):
            event = _joint_edge(a,b,pad,lo,hi,rate)
        if not event:
            found = [_side(a,b,pad,edge,rate) for edge in (lo,hi)]
            if sum(h is not None for h in found) != 1:
                continue
            event = found[0] or found[1]
        frame = int(pos+event["offset"])
        if any(out[idx].get("frame") is not None and
               abs(frame-out[idx]["frame"]) < round(rate*.035)
               for idx in (slot-1,slot+1) if 0 <= idx < len(out)):
            continue
        row.update(event=event, frame=frame, reason=event["method"])
    return out
