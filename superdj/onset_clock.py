"""Bind a proposed control clock to the actual observations of every crop.

Only the primary observations nominate a control. A disagreement, ambiguous
or locked crop can veto it, even when the remaining crops agree. All original
marks and the closing interval are retained for independent readback.
"""
from __future__ import annotations

from collections import Counter

from .attack_anchors import _sample, propose


def inspect_controls(source, shared, passes, listening, points, rate):
    """Offer interior controls only on a cross-checked multi-context timeline."""
    x, y = [list(map(_sample, grid)) for grid in (source, shared)]
    rate = _sample(rate)
    size = len(x)-1
    if (size < 4 or size % 4 or size != len(points) or len(y) != len(x)
            or not 16000 <= rate <= 192000 or not passes or len(passes) != len(listening)):
        raise ValueError("Missing or incompatible control observations")
    for frame in x, y:
        if frame[0] < 0 or any(a >= b for a, b in zip(frame, frame[1:])):
            raise ValueError("Expected strictly increasing positive sample times")
    if min(b-a for frame in (x, y) for a, b in zip(frame, frame[1:]))*1000 <= 54*rate:
        return dict(advisory_only=True, playback_changed=False, selected=[],
                    unavailable="short_interval")
    origins, samples, masks = set(), [[] for _ in points], {}
    for scan, view in zip(passes, listening, strict=True):
        start, stop = _sample(scan["start"]), _sample(scan["stop"])
        if (start in origins or not 0 <= start <= x[0] <= x[-2] < stop
                or _sample(view["start"]) != start or _sample(view["stop"]) != stop
                or len(scan["rows"]) != size or len(view["cells"]) != size):
            raise ValueError("Repeated or inconsistent analysis crop")
        origins.add(start)
        for i, (hit, cell) in enumerate(zip(scan["rows"], view["cells"], strict=True)):
            if any(_sample(p["slot"]) != i or _sample(p["guide"])+start != x[i]
                   for p in (hit, cell)):
                raise ValueError("Control grid changed between contexts")
            event = hit.get("event") or {}
            if (hit.get("secondary_onsets") or cell["status"] == "protected"
                    or any(v.get(k) for v in (hit, event)
                           for k in ("manual", "locked", "clipped", "close_pair"))):
                masks[i] = "protected_or_competing"
            if hit.get("frame") is None or not event:
                continue
            at = _sample(hit["frame"])+start
            if (not start <= at < stop or not event.get("method")
                    or "offset" in event and _sample(event["offset"]) != at-x[i]):
                raise ValueError("Inconsistent source evidence")
            samples[i].append(at)
            if cell["status"] == "paired_review":
                if abs(_sample(cell["first"])+start-at)*4000 > rate:
                    masks[i] = "different_instrument"
    for i, (times, point) in enumerate(zip(samples, points, strict=True)):
        if _sample(point["slot"]) != i or _sample(point["guide"]) != x[i]:
            raise ValueError("Primary and control clocks disagree")
        first = passes[0]["rows"][i]
        if len(passes) < 5:
            masks.setdefault(i, "insufficient_contexts")
        elif point["frame"] is None or not first.get("event") or first.get("frame") is None:
            masks.setdefault(i, "unconfirmed")
        elif len(times) < 4:
            masks.setdefault(i, "insufficient_votes")
        else:
            group = times+[_sample(point["frame"])]
            if (max(group)-min(group))*4000 > rate:
                masks.setdefault(i, "disagreement")
    clock = propose(x, y, passes[0]["rows"], listening[0]["cells"], rate,
                    origin=passes[0]["start"], protected=sorted(masks))
    clock.update(contexts=len(passes), evidence_count=[len(group) for group in samples],
                 vetoes=[[i, masks[i]] for i in sorted(masks)],
                 veto_counts=dict(Counter(masks.values())))
    return clock
