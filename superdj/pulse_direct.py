"""Narrow the gap between source preflight and a full percussion review.

Recheck coarse envelope timings and gaps against the two original signals.
The first sample after joint digital silence, established detail observations,
manual markers and playback tempo remain untouched. No audio is synthesized.
"""
import numpy as np

from .review_percussion import measure_native
from .review_witness import fuse_observations
from .pulse_edges import refine_observed_edges
from .pulse_ramp import recover_gradual
from .pulse_foreground import recover_foreground
from .pulse_masked import recover_masked
from .pulse_detail import refine_attacks
from .pulse_overlap import recover_overlaps


def _audible(y, guides, rate, items):
    # Same peak and margins as the subsequent two-signal comparison. Ignore
    # low energy only in this branch. Quieter paths remain available upstream.
    search = min(round(.035*rate), int(.42*min(np.diff(guides))))
    w = round(.001*rate)
    half = round(.150*rate)
    mask = np.zeros(len(items), bool)
    for i, row in enumerate(items):
        if (row.get("manual") or row.get("locked") or row.get("clipped") or
                row.get("reason") not in ("unverified", "outer_transient", "dual_band_rise")):
            continue
        g = int(guides[i])
        if g < half or g+half > len(y):
            continue
        strip = y[g-search:g+search].astype(float)
        peak = np.mean(strip[:len(strip)//w*w].reshape(-1, 2*w)**2, axis=1).max()
        mask[i] = peak >= 10**(-4.2)
    return mask


def _spaced(events, accepted, i, rate):
    """Keep a verified close pair only with its original, unchanged neighbour.

    The foreground verifier requires independent edge evidence for this
    exception. It does not make a short interval safe for time stretching.
    """
    event = events[i]["event"]
    for j in (i-1, i+1):
        if not 0 <= j < len(events) or accepted[j].get("frame") is None:
            continue
        neighbour = accepted[j]["frame"]
        step = (events[i]["frame"]-neighbour)*(i-j)
        if step >= round(.026*rate):
            continue
        if (step < round(.016*rate) or not event.get("close_pair")
                or not accepted[j].get("event") or events[j].get("frame") != neighbour):
            return False
    return True


def verify_coarse(x, y, ticks, rate, meter, pairs):
    guides = np.asarray(ticks)
    mask = _audible(y, guides, rate, pairs)
    if not mask.any():
        return pairs
    args = dict(fast=True, beats_per_bar=meter, direct_mask=mask)
    raw = measure_native(x, guides, rate, **args)
    layer = measure_native(y, guides, rate, **args)
    events = fuse_observations(x, y, raw, layer, rate, fast=True)
    pending = []
    for i, (row, old) in enumerate(zip(events, pairs)):
        # A coarse mark may already have occupied the slot before the
        # high-band probe. Let that probe inspect the original empty slot
        # once. Earlier gaps without a direct observation already had it.
        # A filtered candidate may precede the real edge. Compare its
        # distance to the old mark only after fitting the causal onset.
        if not mask[i] or (row.get("frame") is None and old.get("frame") is None):
            # Preserve neighbours as spacing guards, never as new evidence.
            events[i] = dict(old, clipped=True)
        else:
            pending.append(i)
    if not pending:
        return pairs
    for refine in (refine_observed_edges, recover_gradual, recover_foreground,
                   recover_masked, refine_attacks, recover_overlaps):
        events = refine(x, y, events, rate)
    result = list(pairs)
    for i in pending:
        row, old = events[i], pairs[i]
        at = row.get("frame")
        if at is None or row.get("clipped") or not row.get("event"):
            continue
        if old.get("frame") is not None:
            if abs(at-old["frame"]) > .001*rate or at == old["frame"]:
                continue
            row["event"]["coarse_frame"] = int(old["frame"])
            row["event"]["coarse_method"] = old["reason"]
        if not _spaced(events, result, i, rate):
            continue
        result[i] = row
    return result
