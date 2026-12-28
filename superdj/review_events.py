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
from .pulse_repeats import recover_stereo_repeats
from .pulse_audit import recover_pulses


def analyze_percussion(source, drums, ticks, rate, *, drum_start=0, contexts=(),
                       short_rises=True, phase_check=True, fading_repeats=True, beats_per_bar=4):
    """Return one observation per proposed sixteenth, excluding the end boundary.

    Ticks and returned frames are in untrimmed source samples. A shortened
    drum estimate must start at the given sample of the same source.
    Unconfirmed cells have event=None and no frame. This is not a tempo finder.
    A repeated attack already active before a trim has only 'clipped' evidence.
    Disable fading_repeats for comparison with v6.1. Also disable
    phase_check to compare against v6.
    """
    if beats_per_bar not in (3, 4) or not isinstance(beats_per_bar, (int, np.integer)):
        raise ValueError("Expected 3 or 4 quarters per bar")
    if (not isinstance(drum_start, (int, np.integer)) or drum_start < 0
            or len(drums) + drum_start > len(source)):
        raise ValueError("Incompatible percussion time base")
    guides = np.asarray(ticks)
    if (guides.ndim == 1 and guides.dtype.kind in 'iu' and len(guides) > 1
            and np.any(np.diff(guides.astype(np.int64)) < .09*rate)):
        # Narrow non-overlapping cells before accepting any observation.
        # Normal-clock refinements assume longer handles between hits.
        raw = measure_native(source, guides, rate, beats_per_bar=beats_per_bar, fast=True)
        local = guides.astype(np.int64)-drum_start
        isolated = measure_native(drums, local, rate, beats_per_bar=beats_per_bar, fast=True)
        found = fuse_observations(source, drums, raw, isolated, rate,
                                  drum_start=drum_start, fast=True)
        if contexts:
            found = recover_contexts(source, drums, raw, found, rate, contexts,
                                     drum_start=drum_start, beats_per_bar=beats_per_bar,
                                     fast=True)
        found = _finish(source, drums, found, rate, drum_start=drum_start,
                        beats_per_bar=beats_per_bar)
        return recover_narrow(source, drums, found, rate, drum_start=drum_start,
                              beats_per_bar=beats_per_bar, short_rises=short_rises,
                              fading_repeats=fading_repeats)
    raw = measure_native(source, ticks, rate, beats_per_bar=beats_per_bar)
    local = np.asarray(ticks, dtype=np.int64) - drum_start
    isolated = measure_native(drums, local, rate, beats_per_bar=beats_per_bar)
    events = corroborate(source, drums, raw, isolated, rate, drum_start=drum_start,
                         contexts=contexts, short_rises=short_rises, beats_per_bar=beats_per_bar)
    if phase_check:
        from .review_consistency import stabilize_hits
        events = stabilize_hits(source, drums, raw, isolated, events, rate,
                                drum_start=drum_start, beats_per_bar=beats_per_bar)
    if fading_repeats:
        from .review_fading import recover_fading_repeats
        events = recover_fading_repeats(source, drums, events, rate,
                                        drum_start=drum_start)
    return _finish(source, drums, events, rate, drum_start=drum_start,
                          beats_per_bar=beats_per_bar)


def corroborate(source, drums, raw, isolated, rate, *, drum_start=0, contexts=(),
                short_rises=True, beats_per_bar=4):
    """Adjudicate two previously measured timelines from the exact same inputs."""
    if beats_per_bar not in (3, 4) or not isinstance(beats_per_bar, (int, np.integer)):
        raise ValueError("Expected 3 or 4 quarters per bar")
    found = fuse_observations(source, drums, raw, isolated, rate, drum_start=drum_start)
    refined = refine_events(source, drums, raw, isolated, found, rate, drum_start=drum_start, beats_per_bar=beats_per_bar)
    repeats = recover_families(source, drums, refined, rate, drum_start=drum_start, beats_per_bar=beats_per_bar)
    if contexts:
        repeats = recover_contexts(source, drums, raw, repeats, rate, contexts, drum_start=drum_start, beats_per_bar=beats_per_bar)
    if short_rises:
        return recover_short_rises(source,drums,repeats,rate,drum_start=drum_start)
    return repeats


def recover_contexts(source, drums, raw, events, rate, contexts, *, drum_start=0,
                     beats_per_bar=4, fast=False):
    """Look for stable attacks whose mask changes with the separator's context.

    Contexts is a bounded sequence of (source_start, drum_estimate) pairs.
    Every accepted event must be found independently at least twice and
    match the original estimate at two different frequency bands.
    """
    if beats_per_bar not in (3, 4) or not isinstance(beats_per_bar, (int, np.integer)):
        raise ValueError("Expected 3 or 4 quarters per bar")
    from copy import deepcopy
    from .review_witness import support, masked_support

    result = deepcopy(events)
    if len(result) != len(raw) or any(r["guide"] != e["guide"] for r,e in zip(raw,result)):
        raise ValueError("Inconsistent source clocks")
    missing = [i for i,r in enumerate(result) if r["event"] is None and
               not (r.get("clipped") or r.get("locked") or r.get("manual"))]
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
        measured = measure_native(layer,ticks-start,rate, beats_per_bar=beats_per_bar, fast=fast)
        resolved = fuse_observations(source,layer,raw,measured,rate,drum_start=start, fast=fast)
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


def recover_narrow(source, drums, events, rate, *, drum_start=0, beats_per_bar=4,
                   short_rises=True, fading_repeats=True):
    """Rescue unresolved narrow cells without feeding a rescue back as a peer.

    Search only within the current cell. Every detector observes the same
    frozen list of earlier anchors. Distinct attacks within a single cell are
    ambiguous, not a reason to move an existing measurement.
    """
    from .review_fading import recover_fading_repeats
    from .review_percussion import _check_inputs

    ticks = _check_inputs(source, [e["guide"] for e in events], rate, fast=True)
    _check_inputs(drums, ticks-drum_start, rate, fast=True)
    if (not isinstance(beats_per_bar, (int, np.integer)) or beats_per_bar not in (3, 4)
            or not isinstance(drum_start, (int, np.integer)) or drum_start < 0
            or drum_start+len(drums) > len(source)):
        raise ValueError("Invalid narrow-cell time base")
    missing = []
    for i, row in enumerate(events):
        if (row["slot"] != i or (row.get("event") and
                row.get("frame") != int(ticks[i])+row["event"]["offset"])):
            raise ValueError("Invalid narrow-cell observation")
        if not (row.get("event") or row.get("clipped") or row.get("locked")
                or row.get("manual")) and row.get("frame") is None:
            missing.append(i)
    if not missing:
        return events
    options = dict(fast=True, drum_start=drum_start)
    detections = [recover_families(source, drums, events, rate,
                                   beats_per_bar=beats_per_bar, **options)]
    if short_rises:
        detections.append(recover_short_rises(source, drums, events, rate, **options))
    if fading_repeats:
        detections.append(recover_fading_repeats(source, drums, events, rate, **options))
    result = list(events)
    for i in missing:
        stride = min(np.diff(ticks[max(i-1, 0):i+2]))
        hits = [s[i] for s in detections if s[i].get("event") and
                abs(s[i]["frame"]-int(ticks[i])) < .44*stride]
        if not hits or np.ptp([s["frame"] for s in hits]) > .00075*rate:
            continue
        # Avoid reporting an already observed adjacent onset twice.
        selected = hits[0]
        if any((selected["frame"]-result[j]["frame"])*(i-j) < .026*rate
               for j in (i-1, i+1) if 0 <= j < len(result) and
               result[j].get("frame") is not None):
            continue
        result[i] = selected
    return result


def _finish(source, drums, events, rate, *, drum_start, beats_per_bar):
    from .pulse_edges import refine_observed_edges
    from .pulse_flanks import recover_outer_hits
    from .pulse_ramp import recover_gradual
    from .pulse_foreground import recover_foreground
    from .pulse_masked import recover_masked
    from .pulse_detail import refine_attacks
    from .pulse_overlap import recover_overlaps
    pulses = recover_pulses(source, drums, events, rate, drum_start=drum_start,
                            beats_per_bar=beats_per_bar)
    measured = recover_stereo_repeats(source, drums, pulses, rate, drum_start=drum_start,
                                      beats_per_bar=beats_per_bar)
    extended = recover_outer_hits(source, drums, measured, rate, drum_start=drum_start)
    sharp = refine_observed_edges(source, drums, extended, rate, drum_start=drum_start)
    gradual = recover_gradual(source, drums, sharp, rate, drum_start=drum_start)
    foreground = recover_foreground(source, drums, gradual, rate, drum_start=drum_start)
    masked = recover_masked(source, drums, foreground, rate, drum_start=drum_start)
    detailed = refine_attacks(source, drums, masked, rate, drum_start=drum_start)
    transients = recover_overlaps(source, drums, detailed, rate, drum_start=drum_start)
    from .pulse_underlay import recover_underlay
    transients = recover_underlay(source, drums, transients, rate, drum_start=drum_start)
    from .pulse_sweeps import refine_sweeps
    measured = refine_sweeps(source, drums, transients, rate, drum_start=drum_start)
    from .pulse_reconcile import reconcile
    from .pulse_pinpoint import refine_recurrent
    placed = reconcile(source, drums, measured, rate, drum_start=drum_start)
    return refine_recurrent(source, drums, placed, rate, drum_start=drum_start,
                            beats_per_bar=beats_per_bar)
