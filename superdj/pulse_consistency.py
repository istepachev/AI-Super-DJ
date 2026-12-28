"""Cross-check overlapping reviews on one original recording, before rendering."""

from collections import Counter, defaultdict
from .pulse_candidates import inspect_candidates
from .pulse_clock import subdivision_guides
from .pulse_consensus import _integer
from .pulse_precision import precision_report


def common_observation(windows, rate):
    """Find one family of measured times common to *every* requested window.

    Each entry is (sample, earliest supporting sample, latest supporting
    sample). Use the entire span. A path of pairwise matches can drift far
    beyond 250 µs. Duplicating an entry never counts as another observation.
    """
    rate = _integer(rate)
    if rate < 16000 or rate > 192000 or len(windows) < 2:
        raise ValueError("Expected multiple windows on one native clock")
    limit = 250 * rate // 1_000_000
    groups = []
    for window in windows:
        group = set()
        for sample, lo, hi in window:
            t, a, b = map(_integer, (sample, lo, hi))
            if not 0 <= a <= t <= b or b-a > limit:
                raise ValueError("Invalid measured bounds")
            group.add((t, a, b))
        groups.append(group)
    if not all(groups):
        return dict(status="incomplete")
    match = None
    for start in sorted({lo for group in groups for _, lo, _ in group}):
        possible = [[v for v in group if start <= v[1] and v[2] <= start+limit]
                    for group in groups]
        if not all(possible):
            continue
        if any(len(slots) != 1 for slots in possible):
            return dict(status="ambiguous")
        chosen = [slots[0] for slots in possible]
        if match is not None and chosen != match:
            return dict(status="ambiguous")
        match = chosen
    if not match:
        return dict(status="disagreement")
    times = [t for t, _, _ in match]
    lo = min(v[1] for v in match)
    hi = max(v[2] for v in match)
    return dict(status="unique", frames=times, span_samples=hi-lo,
                corroborating_frames=[lo, hi])


def _reviewed_rows(report, rate, meter, clock):
    # Rebuild timing from the observations, never a saved verdict or a
    # successful transfer. Two phase probes remain part of the same view.
    passes = report["contexts"]
    probe = report.get("phase_probe")
    primary = precision_report(passes, probe, rate, beats_per_bar=meter)
    if primary["status"] != "measured":
        raise ValueError("Each window needs five contexts and shifted probes")
    ticks = subdivision_guides(clock, subdivision_frames=report.get("subdivision_frames"))
    if list(ticks) != [v["guide"] for v in primary["cells"]]:
        raise ValueError("Window does not reproduce its quarter clock")
    alternatives = inspect_candidates(passes, probe, rate, beats_per_bar=meter)
    if alternatives["status"] != "measured":
        raise ValueError("Missing phase measurements for other instruments")
    extra = defaultdict(list)
    for c in alternatives["cells"]:
        extra[c["slot"]].append((c["frame"], *c["corroborating_frames"]))
    for i, c in enumerate(primary["cells"]):
        rows = [p["rows"][i] for p in passes]
        locked = any(row.get(k) or (row.get("event") or {}).get(k)
                     for row in rows for k in ("locked", "manual", "close_pair"))
        first = None
        if c["status"] in ("same_sample", "within_250us"):
            first = (c["frame"], *c["corroborating_frames"])
        yield c["guide"], i, first, extra[i], locked


def compare_windows(reports, *, recheck=None):
    """Advisory comparison of different ranges of the same file.

    A second time can be useful for inspection even when the primary
    readings already agree. Do not select, edit, replace or approve a beat.
    """
    if not isinstance(reports, (list, tuple)) or not 2 <= len(reports) <= 64:
        raise ValueError("Supply 2 to 64 separate reviews")
    source = reports[0]["source_sha256"]
    rate = _integer(reports[0]["rate"])
    meter = _integer(reports[0]["beats_per_bar"])
    if (not isinstance(source, str) or len(source) != 64
            or any(c not in "0123456789abcdef" for c in source)
            or not 16000 <= rate <= 192000 or meter not in (3, 4)):
        raise ValueError("Invalid source identity or clock")
    seen = set()
    grouped = defaultdict(list)
    for index, report in enumerate(reports):
        if (report.get("schema") != "native-pulse-review-v1"
                or report["source_sha256"] != source or _integer(report["rate"]) != rate
                or _integer(report["beats_per_bar"]) != meter):
            raise ValueError("Expected the same original, rate and meter")
        q = tuple(map(_integer, report["quarter_frames"]))
        if q in seen:
            raise ValueError("Duplicate window")
        seen.add(q)
        for guide, slot, primary, other, locked in _reviewed_rows(report, rate, meter, q):
            grouped[guide, slot % 4].append((index, slot, primary, other, locked))
    cells = []
    counts = Counter()
    for (guide, part), rows in sorted(grouped.items()):
        if len(rows) < 2:
            continue
        origins = [[index, slot] for index, slot, *_ in rows]
        primary = [[first] if first else [] for _, _, first, _, _ in rows]
        main = common_observation(primary, rate)
        if any(row[-1] for row in rows):
            shared = dict(status="protected")
        else:
            shared = common_observation([a+row[3] for a, row in zip(primary, rows)], rate)
        counts["overlapping"] += 1
        counts["primary_"+main["status"]] += 1
        counts["including_other_"+shared["status"]] += 1
        cell = dict(guide=guide, subdivision=part, window_slots=origins,
                    primary=main, including_other=shared)
        if recheck is not None and shared["status"] == "disagreement":
            from .pulse_recheck import reference
            measured = recheck(guide)
            decision = reference(measured, [a+row[3] for a, row in zip(primary, rows)], rate)
            cell.update(stereo_recheck=measured, inspection_reference=decision)
            counts["reference_"+decision["status"]] += 1
        cells.append(cell)
    return dict(schema="native-window-comparison-v1", source_sha256=source,
                rate=rate, beats_per_bar=meter, advisory_only=True, cells=cells,
                status="measured" if cells else "no_common_guides",
                metrics=dict(counts), scope="Same recording. No extra vote or mix approval.")
