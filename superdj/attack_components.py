"""Identify components of the same bright attack stretched by different amounts.

The broad witness already fits inside 250 microseconds in this trial. A new
group may be proposed only for a separately measured discrepancy across
frequencies. Never shift one band against another. Preserve one complete
piece of the original stereo waveform, including known nearby contacts.
"""
from __future__ import annotations

import numpy as np

from .attack_preservation import _check, _verified_patch
from .attack_readback import _delay, _filtered, _full_band, _votes
from .attack_transport import _inputs
from .source_deck_fronts import measure_deck_fronts


def _evidence(source, deck, src, dst, rate):
    """Measure each band in isolation and repeat in left and right channels."""
    radius = round(.037*rate)
    if rate < 32000 or min(src, dst, len(source)-src, len(deck)-dst) < radius:
        return []
    x, y = [_filtered(p[t-radius:t+radius].astype(float), rate)
            for p, t in ((source, src), (deck, dst))]
    whole = _delay(x, y, radius, rate)
    if sum(map(_full_band, whole)) < 3:
        return []
    channels = [_delay([a[:, c:c+1] for a in x], [b[:, c:c+1] for b in y], radius, rate)
                for c in range(2)]
    facts = []
    for k, view in enumerate(whole):
        if not _full_band(view):
            continue
        left, right = [ch[k] for ch in channels]
        votes = [_votes(v) for v in (view, left, right)]
        lags = sum(votes, [])
        first, last = min(lags), max(lags)
        if (last-first)*8000 > rate:
            return []
        facts.append(dict(band=k, stereo=view, left=left, right=right,
                          span=[first, last], both=all(len(v) >= 2 for v in votes)))
    return facts


def _separate(facts, delta, rate):
    """Require a resolved split in both channels, not a close threshold tie."""
    if len(facts) < 3:
        return False
    near, far = [], []
    for z in facts:
        lo, hi = z["span"]
        if max(abs(lo-delta), abs(hi-delta))*4000 <= rate:
            near.append(z)
        elif (lo > delta or hi < delta) and min(abs(lo-delta), abs(hi-delta))*4000 > rate:
            far.append(z)
        else:
            return False
    if not near or not far or not all(any(v["both"] for v in group) for group in (near, far)):
        return False
    a = [s for z in near for s in z["span"]]
    b = [s for z in far for s in z["span"]]
    return (max(max(a)-min(a), max(b)-min(b))*4000 <= rate
            and min(abs(x-y) for x in a for y in b)*4000 > rate
            and max(abs(x-y) for x in a for y in b)*1000 <= rate)


def _reason(hit, at, marks, rate):
    if (hit["method"] != "bright" or hit.get("offset") is None
            or hit.get("matched_offset") is None or hit.get("source_front") is None
            or "competing_offset" in hit or hit.get("correlation", 0) < .65):
        return "missing_primary"
    phase = int(hit["source_front"]-at)
    if (abs(phase) > round(rate*.010) or max(abs(m-phase) for m in marks)*1000 > rate):
        return "separate_contacts"
    primary = [0, hit["offset"]-phase, hit["matched_offset"]-phase]
    if (max(primary)-min(primary))*4000 > rate:
        return "primary_disagreement"


def review_components(source, deck, source_frames, deck_frames, rate, groups, *, protected=()):
    """Trial a split only for explicitly nominated and unprotected native groups.

    The ordinary transport decision cannot be overridden. Cells with a large
    primary discrepancy are outside this review. A failed trial returns the
    original deck or a candidate containing only the valid independent cells.
    """
    src, dst, rate, groups, avoid = _inputs(
        source, deck, source_frames, deck_frames, rate, groups, protected)
    original = measure_deck_fronts(source, deck, src, dst, rate)
    report = dict(schema="component-preservation-v1", candidate_only=True, cleared=False,
                  original=original, transferred=[], refused=[], joins=[], bands=[])
    changes, patches = {}, []
    output = deck.copy()
    for i, marks in sorted(groups.items()):
        hit = original[i]
        reason = "protected" if i in avoid else _reason(hit, src[i], marks, rate)
        if reason:
            report["refused"].append(dict(index=i, reason=reason))
            continue
        phase = int(hit["source_front"]-src[i])
        before = _evidence(source, deck, src[i]+phase, dst[i]+phase, rate)
        if not _separate(before, hit["offset"]-phase, rate):
            report["refused"].append(dict(index=i, reason="unconfirmed_split"))
            continue
        # The complete native core spans every measured component, including
        # partial and channel-specific matches inside the search aperture.
        result, reason = _verified_patch(source, deck, src, dst, rate, i, marks, hit, before,
                                         reserve=set(groups) | avoid, complete_core=True)
        if result is None:
            report["refused"].append(dict(index=i, reason=reason))
            continue
        start, patch, entry, joins = result
        entry["method"] = "native_components"
        output[start:start+len(patch)] = patch
        changes[i] = entry
        patches.extend(joins)
    if not changes:
        return deck, report
    after, why = _check(source, deck, output, src, dst, rate, original, changes)
    checked = []
    if after is not None:
        for i, entry in changes.items():
            phase = entry["phase"]
            bands = _evidence(source, output, src[i]+phase, dst[i]+phase, rate)
            measured = {z["band"]: z for z in bands}
            if (not all(z["band"] in measured and measured[z["band"]]["span"] == [0, 0]
                        and (not z["both"] or measured[z["band"]]["both"])
                        for z in entry["witnesses"]) or
                    any(z["span"] != [0, 0] for z in bands)):
                why = "unverified_bands"
                break
            checked.append(dict(index=i, bands=bands))
    if why:
        report["refused"].extend(dict(index=i, reason=why) for i in changes)
        return deck, report
    report.update(transferred=list(changes.values()), verified=after, joins=patches, bands=checked)
    return output, report
