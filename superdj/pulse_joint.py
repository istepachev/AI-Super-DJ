"""Cross-check a leading stereo edge with an independent drum onset.

Estimates are made on the physical waveforms before any time mapping. Moving
the search clock must not move either estimator. A distant second instrument
can be reported for review but must not replace the original observation.
"""
from numbers import Integral

import numpy as np

from .pulse_delay import aligned, local_delay, waveform_needs_delay
from .pulse_masked import _confirm
from .pulse_spatial import source_fronts
from .review_percussion import _check_inputs


_MOVABLE = frozenset(("multiband", "masked_waveform", "extended_edge", "bright_attack",
                      "stereo_rise", "dual_band_rise", "outer_transient"))


def _protected(row):
    e = row.get("event") or {}
    return (any(row.get(k) or e.get(k) for k in ("locked", "manual", "clipped", "close_pair", "chirp_fit"))
            or bool(row.get("bass_body"))
            or (row.get("frame") is not None and
                (not e or row.get("reason") not in _MOVABLE or e.get("raw_agreement"))))


def _locate(z, ticks, rate, useful, move, full):
    """Shift the requested centres, never the sound or individual candidates."""
    out = {}
    if not np.any(useful):
        return out
    # Ignore a cropped edge instead of zero-padding it. Interior spacing
    # and numbering are unchanged even if the first guide is at frame 0.
    from scipy.signal import butter
    from .pulse_spatial import _single
    filt = butter(3,570.,fs=rate,output="sos")
    margin = round(.056*rate)
    for i in np.flatnonzero(useful):
        gaps = np.diff(ticks[max(0,i-1):i+2])
        radius = min(round(.065*rate),(int(min(gaps))-1)//2)
        centre = int(ticks[i])+move
        start = centre-radius-margin
        stop = centre+radius+margin+1
        if start<0 or stop>len(z):
            continue
        try:
            got = _single(z[start:stop],centre-start,radius,radius,rate,filt,full)
        except np.linalg.LinAlgError:
            continue
        if got and abs(got[0]+start-centre)<=radius:
            out[int(i)] = int(got[0]+start)
    return out


def _replicate(x, y, ticks, rate, trials, full):
    """Both source and drum attacks must survive early and late searches."""
    move = round(.003875*rate)
    candidates = {i:list(v) for i,v in trials.items()}
    for h in (-move,move):
        for z in (x,y):
            if not candidates:
                return {}
            useful = np.zeros(len(ticks),dtype=bool)
            useful[list(candidates)] = True
            hits = _locate(z,ticks,rate,useful,h,full)
            for i in list(candidates):
                if i not in hits:
                    del candidates[i]
                    continue
                observations = candidates[i]
                observations.append(hits[i])
                if ((max(observations)-min(observations))*1.e6 > 250*rate or
                        (max(observations[::2])-min(observations[::2]))*1.e6 > 100*rate or
                        (max(observations[1::2])-min(observations[1::2]))*1.e6 > 100*rate):
                    del candidates[i]
    return candidates


def _guard(x,y,t,rate):
    """Reject ambiguous waveform timing, low-level residue and exact looping aliases."""
    w = round(.068*rate)
    slip = round(.017*rate)
    if t-w-slip < 0 or t+w+slip > len(x):
        return
    width = round(.010*rate)
    fresh = y[t:t+width].astype(float)
    if np.max(np.abs(fresh)) < .003 or np.mean(fresh*fresh)<1.e-6:
        return
    checks = _confirm(x,y,t,rate)
    if len(checks)!=2:
        return
    if waveform_needs_delay(checks, rate):
        delay = local_delay(x, y, t, rate)
        if not delay or abs(delay["lag"])*1.e6 > 125.*rate:
            return
    for sign in (-1,1):
        p = t+sign*slip
        if len(_confirm(x[t-w:t+w],y[p-w:p+w],w,rate)) == 2:
            return
    return checks


def checked_span(source, drums, rows, rate, drum_start):
    """Check frame coordinates once before evaluating either estimator."""
    if (not isinstance(drum_start,Integral) or isinstance(drum_start,bool)
            or drum_start<0 or drum_start+len(drums)>len(source)):
        raise ValueError("Invalid drum span")
    offset = int(drum_start)
    x = source[offset:offset+len(drums)]
    y = drums
    g = _check_inputs(source,[p["guide"] for p in rows],rate,fast=True)-offset
    _check_inputs(y,g,rate,fast=True)
    for i,r in enumerate(rows):
        if (r["slot"] != i or (r.get("event") and
                r.get("frame")!=int(g[i])+offset+r["event"]["offset"])):
            raise ValueError("Inconsistent source evidence")
    return x, g, offset


def triangulate(source, drums, rows, rate, *, drum_start=0, full=True):
    """Return additional double confirmations with prior times retained.

    The output is local to one pass. Displaced-clock tests are not votes.
    No extrapolation across cuts, drum gaps or into another grid cell.
    """
    x, g, offset = checked_span(source, drums, rows, rate, drum_start)
    y = drums
    mask = np.array([not _protected(row) for row in rows])
    if not np.any(mask):
        return []
    raw = source_fronts(x,g,rate,mask=mask,full=full)
    for i,r in enumerate(raw):
        f = r.get("frame")
        prior = rows[i].get("frame")
        if (f is None or r["reason"] == "variance" or
                (prior is not None and abs(f+offset-prior)*1.e6 <= 250*rate)):
            mask[i] = False
    if not np.any(mask):
        return []
    layers = source_fronts(y,g,rate,mask=mask,full=full)
    return compare_candidates(x, y, rows, rate, g, offset, raw, layers, full)


def compare_candidates(x, y, rows, rate, g, offset, raw, layers, full):
    """Share the two independent lists of arrivals across the checks."""
    trials = {}
    for i,(p,d) in enumerate(zip(raw,layers)):
        u,v = p.get("frame"),d.get("frame")
        prior = rows[i].get("frame")
        if (_protected(rows[i]) or u is None or v is None or p["reason"] == "variance" or
                (prior is not None and abs(u+offset-prior)*1.e6 <= 250*rate)):
            continue
        if abs(v-u)*1.e6 <= 250*rate:
            trials[i] = (u,v)
    repeated = _replicate(x,y,g,rate,trials,full)
    found = []
    for i,times in repeated.items():
        t = times[0]
        views = _guard(x,y,t,rate)
        if not views:
            continue
        f = t+offset
        prior = rows[i].get("frame")
        kind = "additional" if prior is not None and abs(f-prior) > .003*rate else (
            "new" if prior is None else "refinement")
        extra = {}
        strict = waveform_needs_delay(views, rate, raw[i]["reason"])
        if not aligned(x, y, t, rate, extra, require=strict):
            continue
        found.append(dict(slot=i, frame=f, action=kind, source_method=raw[i]["reason"],
                          drum_method=layers[i]["reason"], prior_frame=prior,
                          trials=[int(v+offset) for v in times], waveforms=views, **extra,
                          spread_us=round((max(times)-min(times))*1.e6/rate,3)))
    return found


def _integrate(rows, proposals, rate):
    """Accept only a missing or nearby onset with independent corroboration."""
    out = list(rows)
    for p in proposals:
        i,t = p["slot"],p["frame"]
        r = out[i]
        if p["action"] == "additional" or _protected(r):
            continue
        if any((t-out[j]["frame"])*(i-j) < .026*rate for j in (i-1,i+1)
               if 0<=j<len(out) and out[j].get("frame") is not None):
            continue
        event = dict(method="joint_stereo", offset=t-int(r["guide"]), raw_agreement=True, proof=p)
        if r.get("event"):
            event.update(prior_frame=r["frame"], prior=r["event"])
        out[i] = dict(r, frame=t, reason=event["method"], event=event)
    return out

def refine_joint(source, drums, rows, rate, *, drum_start=0, full=True):
    """Retain the original receipt for every refined observation."""
    proofs = triangulate(source, drums, rows, rate, drum_start=drum_start, full=full)
    return _integrate(rows, proofs, rate)
