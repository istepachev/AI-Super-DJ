"""Detect stereo percussion at each division of a supplied natural clock.

Keep the uncut source and a corresponding isolated drum estimate separate.
No separated audio enters the rendered decks.
"""
import numpy as np

from .review_percussion import measure_native
from .review_witness import fuse_observations
from .review_precursors import refine_events
from .review_families import recover_families
from .review_residual import recover_short_rises


def analyze_percussion(source, drums, ticks, rate, *, drum_start=0, contexts=(),
                       short_rises=True, phase_check=True, fading_repeats=True):
    """Return one observation per proposed sixteenth, excluding the end boundary.

    Ticks and returned frames are in untrimmed source samples. A shortened
    drum estimate must start at the given sample of the same source.
    Unconfirmed cells have event=None and no frame. This is not a tempo finder.
    A repeated attack already active before a trim has only 'clipped' evidence.
    Disable fading_repeats for comparison with v6.1. Also disable
    phase_check to compare against v6.
    """
    if (not isinstance(drum_start, (int, np.integer)) or drum_start < 0
            or len(drums) + drum_start > len(source)):
        raise ValueError("Incompatible percussion time base")
    raw = measure_native(source, ticks, rate)
    local = np.asarray(ticks, dtype=np.int64) - drum_start
    isolated = measure_native(drums, local, rate)
    events = corroborate(source, drums, raw, isolated, rate, drum_start=drum_start,
                         contexts=contexts, short_rises=short_rises)
    if phase_check:
        from .review_consistency import stabilize_hits
        events = stabilize_hits(source, drums, raw, isolated, events, rate,
                                drum_start=drum_start)
    if fading_repeats:
        from .review_fading import recover_fading_repeats
        events = recover_fading_repeats(source, drums, events, rate,
                                        drum_start=drum_start)
    return events


def corroborate(source, drums, raw, isolated, rate, *, drum_start=0, contexts=(),
                short_rises=True):
    """Adjudicate two previously measured timelines from the exact same inputs."""
    found = fuse_observations(source, drums, raw, isolated, rate, drum_start=drum_start)
    refined = refine_events(source, drums, raw, isolated, found, rate, drum_start=drum_start)
    repeats = recover_families(source, drums, refined, rate, drum_start=drum_start)
    if contexts:
        repeats = recover_contexts(source, drums, raw, repeats, rate, contexts, drum_start=drum_start)
    if short_rises:
        return recover_short_rises(source,drums,repeats,rate,drum_start=drum_start)
    return repeats


def recover_contexts(source, drums, raw, events, rate, contexts, *, drum_start=0):
    """Look for stable attacks whose mask changes with the separator's context.

    Contexts is a bounded sequence of (source_start, drum_estimate) pairs.
    Every accepted event must be found independently at least twice and
    match the original estimate at two different frequency bands.
    """
    from copy import deepcopy
    from .review_witness import support, masked_support

    result = deepcopy(events)
    if len(result) != len(raw) or any(r["guide"] != e["guide"] for r,e in zip(raw,result)):
        raise ValueError("Inconsistent source clocks")
    missing = [i for i,r in enumerate(result) if r["event"] is None]
    if not missing:
        return result
    ticks = np.array([r["guide"] for r in raw],dtype=np.int64)
    evidence = {i: [] for i in missing}
    seen = {drum_start}
    for start, layer in contexts:
        if not isinstance(start,(int,np.integer)) or start < 0:
            raise ValueError("Invalid separation context")
        if start in seen:
            continue
        seen.add(start)
        measured = measure_native(layer,ticks-start,rate)
        resolved = fuse_observations(source,layer,raw,measured,rate,drum_start=start)
        for i in missing:
            candidate = resolved[i].get("event")
            if candidate:
                evidence[i].append(dict(start=int(start),offset=candidate["offset"],
                                        method=candidate["method"]))
        del layer
    width = round(.05*rate)
    for i, hits in evidence.items():
        if len(hits)<2:
            continue
        # Allow mask variance, never average two different attacks together.
        values = [r["offset"] for r in hits]
        if max(values)-min(values) > .00075*rate:
            continue
        offset = min(values,key=lambda n: abs(n-np.median(values)))
        frame = int(ticks[i]+offset)
        k = frame-drum_start
        if k<width or k+width>len(drums):
            continue
        a,b = source[frame-width:frame+width],drums[k-width:k+width]
        matched = support(a,b,rate)
        if len(matched)<2:
            used = {r["band"] for r in matched}
            matched += [m for m in masked_support(a,b,rate) if m["band"] not in used]
        if len(matched)<2:
            continue
        e = dict(method="context_repeat",offset=offset,proof=hits,matches=matched)
        result[i].update(event=e,frame=frame,reason=e["method"])
    return result
