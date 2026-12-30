"""Suggest quota-preserving alternatives after an automatic pacing refusal.

A weak chapter describes one plan, not the recording. These are priorities
for the existing finite planner. All physical validation still runs.
"""
from pathlib import Path


def balanced_proposals(current, by_id, missing, required, request, *, blocked=(),
                       times=None, past=None):
    """Try local category replacements, then a viable smaller membership.

    Do not discard optional tracks from a different category to hide a ratio
    error. The whole selection is rebuilt for each permitted rounded count.
    """
    share = request.get("primary_source_share")
    if not share or not request.get("automatic_selection") or request.get("fixed_order") is not None:
        return
    primary = set(share["main_ids"])
    forced = set(required)
    blocked = set(blocked)
    weak = set(blocked)
    times = times or {}
    past = past or {}
    if not blocked:
        weak.update(k for k in current if k in times and not 119.95 <= times[k] <= 300.05)
    weak.difference_update(forced)
    if not weak:
        return

    def capacity(k):
        row = by_id[k]
        return min(240., float(row.get("duration", row.get("duration_seconds", 0))))

    def folder(k):
        row = by_id[k]
        return row.get("folder") or str(Path(row.get("path", "")).parent).casefold()

    def trouble(k):
        t = times.get(k, 210.)
        return (k in weak, past.get(k, 0), max(0., 180-t, t-240.), -capacity(k), k)

    affected = {k in primary for k in weak}
    counts = {side: sum((k in primary) == side for k in current) for side in (True, False)}
    # Reducing the total by one often leaves the affected category at
    # exactly the same quota. Find the first step that actually helps.
    can_drop = request.get("explicit_count") is None
    steps = [len(current)]
    if can_drop:
        for size in range(len(current)-1, max(1, len(forced)-1), -1):
            if size*240 < request["minimum_seconds"]:
                break
            n = (share["percent"]*size+50)//100
            if any((n if side else size-n) < counts[side] for side in affected):
                steps.append(size)
                break
    emitted = set()
    for size in steps:
        n = (share["percent"]*size+50)//100
        # For a smaller selection also try removing the offending position
        # without a swap. Never remove user locks or introduce a blocked ID.
        for swap in ((True, False) if size < len(current) else (True,)):
            removed, replacements = set(), {}
            valid = True
            for side, target in ((True, n), (False, size-n)):
                trim = counts[side] - target
                options = sorted((k for k in current if k not in forced and
                                  (k in primary) == side), key=trouble, reverse=True)
                if trim < 0 or trim > len(options):
                    valid = False
                    break
                removed.update(options[:trim])
                choices = [k for k in missing if k not in blocked and
                           k not in current and (k in primary) == side]
                for k in options[trim:]:
                    if not choices or k not in weak or not swap:
                        break
                    reserve = min(choices, key=lambda r: (
                        folder(r) != folder(k), past.get(r, 0), -capacity(r), r))
                    replacements[k] = reserve
                    choices.remove(reserve)
            ids = tuple(replacements.get(k,k) for k in current if k not in removed)
            if (not valid or len(ids)!=size or len(set(ids))!=size or
                    blocked.intersection(ids) or not forced.issubset(ids) or
                    len(set(ids).intersection(primary))!=n or
                    ids==tuple(current) or ids in emitted):
                continue
            emitted.add(ids)
            yield ids
