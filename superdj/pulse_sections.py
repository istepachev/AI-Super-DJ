"""Identify whole-bar windows supported by measurements before rendering.

The caller supplies the first downbeat on each source. A valid window has
a measurement for *every* requested cell across multiple separation origins
and both clock shifts. The search does not shrink the requested duration,
create missing hits, or decide whether the two phrases work musically.
"""
from .pulse_consensus import _integer
from .pulse_clock import subdivision_guides
from .pulse_precision import precision_report
from .review_stretch import landmark_conflicts


def _check_clock(clock, rate, divisions=None):
    samples = [_integer(t) for t in clock]
    ticks = [int(t) for t in subdivision_guides(samples, subdivision_frames=divisions)]
    if any(v-u < rate*.06 for u, v in zip(ticks, ticks[1:]+[samples[-1]])):
        raise ValueError("Unusable target spacing")
    return ticks


def _lane(report, ticks, rate, meter, phase, complete):
    quality = precision_report(report["contexts"], report.get("phase_probe"), rate,
                               beats_per_bar=meter)
    if quality["status"] != "measured":
        return dict(status=quality["status"], eligible=[], rejected=[])
    rows = quality["cells"]
    guides = report.get("quarter_frames")
    if guides is not None and _check_clock(guides, rate, report.get("subdivision_frames")) != [
            q["guide"] for q in rows]:
        raise ValueError("Changed source clock for section review")
    measured = [q["status"] in ("same_sample", "within_250us") for q in rows]
    locked = set()
    for c in report["contexts"]:
        for i, point in enumerate(c["rows"]):
            e = point.get("event") or {}
            if (point.get("manual") or point.get("locked") or e.get("manual") or e.get("locked")):
                if not measured[i] or point.get("frame") != rows[i]["frame"]-c["start"]:
                    locked.add(i)
    eligible, rejected = [], []
    n = len(ticks)
    for start in range(4*phase, len(rows)-n+1, 4*meter):
        end = start+n
        missing = [i for i in range(start, end, 1 if complete else 4) if not measured[i]]
        conflicts = [i for i in range(start, end) if i in locked]
        base = dict(first_quarter=start//4, end_exclusive=end//4)
        if missing or conflicts:
            rejected.append(dict(base, missing=missing, locked_conflict=conflicts))
            continue
        selected = [i for i in range(start, end) if measured[i]]
        points = [(rows[i]["frame"], ticks[i-start]) for i in selected]
        bad = landmark_conflicts(points, rate)
        if bad:
            rejected.append(dict(base, spacing=[
                dict(left=selected[p["left"]], right=selected[p["right"]], reason=p["reason"])
                for p in bad]))
            continue
        relative = [max((b-a)/(v-u), (v-u)/(b-a))
                    for (a, u), (b, v) in zip(points, points[1:])]
        eligible.append(dict(base, measured=len(selected),
                             same_sample=sum(rows[i]["status"] == "same_sample" for i in selected),
                             max_spread_samples=max(rows[i]["span_samples"] for i in selected),
                             maximum_ratio=max(relative), start_frame=points[0][0]))
    eligible.sort(key=lambda p: (-p["measured"], p["maximum_ratio"], -p["same_sample"],
                                 p["max_spread_samples"], p["first_quarter"]))
    return dict(status="measured", eligible=eligible, rejected=rejected,
                source_quarters=len(rows)//4, checked_windows=len(eligible)+len(rejected),
                per_division=quality["per_division"])


def pair_sections(outgoing, incoming, target_quarter_frames, *,
                  first_downbeats, all_subdivisions=False, target_subdivision_frames=None):
    """Review distinct sources of possibly unequal length. Indices start at zero."""
    rate = _integer(outgoing["rate"])
    meter = _integer(outgoing["beats_per_bar"])
    if (not 16000 <= rate <= 192000 or meter not in (3, 4)
            or rate != _integer(incoming["rate"]) or meter != _integer(incoming["beats_per_bar"])
            or outgoing.get("role") != "tail" or incoming.get("role") != "head"):
        raise ValueError("Expected tail and head at one sample rate and meter")
    hashes = [v["source_sha256"] for v in (outgoing, incoming)]
    if (hashes[0] == hashes[1] or any(not isinstance(s, str) or len(s) != 64 or
                                    set(s)-set("0123456789abcdef") for s in hashes)):
        raise ValueError("Expected two different source recordings")
    if (type(all_subdivisions) is not bool or not isinstance(first_downbeats, (list, tuple))
            or len(first_downbeats) != 2 or any(not 0 <= _integer(k) < meter for k in first_downbeats)):
        raise ValueError("Supply the downbeat phase of both sources")
    ticks = _check_clock(target_quarter_frames, rate, target_subdivision_frames)
    if not ticks or len(ticks) % (4*meter):
        raise ValueError("Select a whole number of target bars")
    results = [_lane(report, ticks, rate, meter, int(phase), all_subdivisions)
               for report, phase in zip((outgoing, incoming), first_downbeats)]
    selected = None
    if all(r["eligible"] for r in results):
        selected = [r["eligible"][0]["first_quarter"] for r in results]
    return dict(status="available" if selected is not None else "no_verified_pair",
                first_quarters=selected, beats_per_bar=meter, quarter_count=len(ticks)//4,
                source_sha256=hashes, required_per_deck=len(ticks) if all_subdivisions else len(ticks)//4,
                target_quarter_frames=list(map(int, target_quarter_frames)),
                **({"target_subdivision_frames": ticks} if target_subdivision_frames is not None else {}),
                outgoing=results[0], incoming=results[1],
                scope="Source timing and interior spacing only. Check trims, phrase, stretch and blend.")
