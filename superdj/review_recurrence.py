"""Plan a separate listening comparison, never edit measured attacks."""
from numbers import Integral

from .review_stretch import landmark_conflicts


def _integer(value):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError("Non-integer comparison time")
    return int(value)


def comparison_plan(rows, report, rate, *, start, end, stop, allow_sustain=False):
    """Offer unique stereo repeats only in gaps between pre-existing marks.

    Source frames are absolute, target frames are local. A repeat is usable
    only if the matching reference is preserved at that exact source frame.
    The caller must independently verify audio and joins, including sustained
    centres, after screening spacing. No output is a percussion observation.
    """
    start, end, stop, rate = map(_integer, (start, end, stop, rate))
    if (report["status"] != "measured" or not rows or start < 0 or end <= start or stop <= 0
            or type(allow_sustain) is not bool):
        raise ValueError("Invalid comparison region")
    used = {}
    last = -1
    for i, row in enumerate(rows):
        target = _integer(row["target"])
        if _integer(row["slot"]) != i or not last < target < stop:
            raise ValueError("Invalid playback grid")
        last = target
        if row.get("frame") is not None:
            frame = _integer(row["frame"])-start
            if not 0 <= frame < end-start or (frame == 0) != (target == 0):
                raise ValueError("Reference outside trim")
            used[i] = (frame, target)

    def edges(added):
        return sorted({(0, 0), (end-start, stop), *used.values(), *added.values()},
                      key=lambda pair: pair[1])

    if landmark_conflicts(edges({}), rate, allow_sustain=allow_sustain):
        raise ValueError("Original marked intervals must be reviewed first")
    candidates = {}
    skipped = {}
    seen = set()
    for cell in report["cells"]:
        i = _integer(cell["slot"])
        if (not 0 <= i < len(rows) or i in seen
                or _integer(rows[i]["guide"]) != _integer(cell["guide"])):
            raise ValueError("Stale or duplicate relative comparison")
        seen.add(i)
        if cell["status"] != "relative":
            continue
        if i in used or any(rows[i].get(k) for k in ("locked", "manual", "close_pair", "clipped")):
            skipped[i] = "preserved"
            continue
        matches = cell["matches"]
        frame = _integer(cell["relative_frame"])
        offsets = [_integer(u) for m in matches for u in m["offsets"]]
        if (not offsets or any(len(m["offsets"]) != 3 for m in matches)
                or frame-_integer(cell["guide"]) not in [m["offsets"][0] for m in matches]
                or max(offsets)-min(offsets) != _integer(cell["spread_samples"])
                or (max(offsets)-min(offsets))*1_000_000 > 250*rate):
            raise ValueError("Ambiguous relative match")
        peers = [(_integer(m["peer"]), _integer(m["peer_frame"])) for m in matches]
        if any(j not in used or used[j][0]+start != t or (i-j)%4 or abs(i-j) < 8
               for j, t in peers):
            skipped[i] = "missing_reference"
            continue
        if not start < frame < end or not rows[i]["target"]:
            skipped[i] = "trim"
            continue
        candidates[i] = (frame-start, _integer(rows[i]["target"]))

    # When two proposed marks are in conflict, retain neither. No order
    # dependence, removal of an existing mark, or chained references.
    while candidates:
        points = edges(candidates)
        bad = landmark_conflicts(points, rate, allow_sustain=allow_sustain)
        if not bad:
            break
        conflicts = {points[b[k]] for b in bad for k in ("left", "right")}
        rejected = [i for i, pair in candidates.items() if pair in conflicts]
        if not rejected:
            raise ValueError("Conflicting fixed marks")
        for i in rejected:
            candidates.pop(i)
            skipped[i] = "spacing"

    return dict(landmarks=edges(candidates), comparison_slots=sorted(candidates),
                skipped=skipped, comparison_only=True, audio_verified=False)
