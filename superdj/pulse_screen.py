"""Compare measured source onsets on a proposed clock before either stretch.

The map assumes linear motion between adjacent quarter boundaries. Do not
substitute the predictions for measurement of the stretched or mixed PCM.
"""
from numbers import Integral

from .pulse_clock import subdivision_guides
from .pulse_intervals import projected_ranges, projected_samples
from .pulse_transfer import pair_forecast


def _integer(value):
    if not isinstance(value, Integral) or isinstance(value, bool):
        raise ValueError("Non-integer pulse frame or label")
    return int(value)


def _clock(values, divisions=None):
    q = [_integer(n) for n in values]
    ticks = [int(g) for g in subdivision_guides(q, subdivision_frames=divisions)]
    return q, ticks


def _witness(report, ticks):
    """Use only the review's primary layer, never a guide, peer or optional track."""
    from .pulse_consensus import context_consensus

    contexts = report.get("contexts", ())
    if len(contexts) == 1:
        origin = _integer(contexts[0]["start"])
        stop = _integer(contexts[0]["stop"])
        rows = contexts[0]["rows"]
        if len(rows) != len(ticks) or not 0 <= origin < stop:
            raise ValueError("Inconsistent source crop")
        for i, row in enumerate(rows):
            if (_integer(row["slot"]) != i or origin+_integer(row["guide"]) != ticks[i]
                    or not origin <= ticks[i] < stop):
                raise ValueError("Source observation clock mismatch")
            event = row.get("event")
            frame = row.get("frame")
            if not event or row.get("clipped") or frame is None:
                yield None
                continue
            t = origin + _integer(frame)
            if not origin <= t < stop or t-ticks[i] != _integer(event["offset"]):
                raise ValueError("Inconsistent source attack")
            yield t
    elif len(contexts) >= 3:
        agreed = context_consensus(contexts, report["rate"], beats_per_bar=report["beats_per_bar"])
        if [row["guide"] for row in agreed] != ticks:
            raise ValueError("Consensus clock mismatch")
        yield from (row["frame"] for row in agreed)
    else:
        raise ValueError("Missing or incomplete source observations")


def _project(report, role, rate, target, ticks):
    if (report.get("schema") != "native-pulse-review-v1" or report.get("role") != role
            or _integer(report["rate"]) != rate or _integer(report["beats_per_bar"]) not in (3, 4)):
        raise ValueError("Incompatible source review")
    grid, guides = _clock(report["quarter_frames"], report.get("subdivision_frames"))
    points = report["points"]
    if len(grid) != len(target) or len(points) != len(ticks):
        raise ValueError("Mismatched beat count")
    rows = []
    outside = []
    for i, measured in enumerate(_witness(report, guides)):
        p = points[i]
        t = p.get("frame")
        if (_integer(p["slot"]) != i or _integer(p["guide"]) != guides[i]
                or _integer(p["subdivision"]) != i % 4
                or (t is not None and _integer(t) != measured) or t is None and measured is not None):
            raise ValueError("Point inconsistent with measured source")
        estimate = None
        if t is not None:
            t = int(t)
            width = min(abs(guides[j]-guides[i]) for j in (i-1, i+1) if 0 <= j < len(guides))
            if abs(t-guides[i])*2 >= width:
                raise ValueError("Onset outside its assigned subdivision")
            # Early attacks at a tempo change belong to the previous
            # segment. A pre-roll observation is outside this stretch.
            delta = projected_samples(grid, target, ticks[i], t)
            if delta is not None:
                estimate = float(delta*1_000_000/rate)
            else:
                outside.append(i)
        rows.append([guides[i], t, p["reason"], estimate is not None, estimate])
    section = dict(cells=rows, target_frames=ticks)
    return dict(source_subdivisions=dict(rate=rate, divisions=4, roles={role:section})), outside


def screen_pair(outgoing, incoming, target_quarter_frames, *, target_subdivision_frames=None):
    """Advisory pairwise, absolute and missing observations on the common clock."""
    rate = _integer(outgoing["rate"])
    if not 16000 <= rate <= 192000:
        raise ValueError("Unsupported sample rate")
    hashes = [item["source_sha256"] for item in (outgoing, incoming)]
    if not all(isinstance(s, str) and len(s) == 64 and
               all(c in "0123456789abcdef" for c in s) for s in hashes) or hashes[0] == hashes[1]:
        raise ValueError("Expected distinct source digests")
    target, ticks = _clock(target_quarter_frames, target_subdivision_frames)
    a, left = _project(outgoing, "tail", rate, target, ticks)
    b, right = _project(incoming, "head", rate, target, ticks)
    result = pair_forecast(a, b, rate, project_outgoing=True, project_incoming=True)
    corroborated = projected_ranges(outgoing, incoming, rate, target, ticks)
    result.update(source_sha256=hashes, corroborated=corroborated, quarter_frames=target, outside_map_a=left,
                  outside_map_b=right, interpolation="linear between adjacent quarter boundaries")
    if target_subdivision_frames is not None:
        result["target_subdivision_frames"] = ticks
    return result
