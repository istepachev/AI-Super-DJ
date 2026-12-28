"""Source repeatability across crop boundaries AND shifted beat guides.

All times must refer to the same original stereo samples. These figures
measure repeatability only. In particular they are not a timing error against
labelled truth, a recall estimate or a verdict on a rendered transition.
"""
from collections import Counter

from .pulse_consensus import context_consensus, _integer


def _summary(cells):
    counts = Counter(row["status"] for row in cells)
    return dict(total=len(cells), observed=sum(row["frame"] is not None for row in cells),
                repeated=counts['same_sample']+counts['within_250us'],
                same_sample=counts['same_sample'], statuses=dict(counts))


def _probe_frames(probe, window, slot):
    entry = probe["cells"][slot]
    if _integer(entry["slot"]) != slot:
        raise ValueError("Incorrect slot in phase observations")
    first = window["rows"][slot]
    measured = None if first.get("clipped") else first.get("frame")
    if entry["original"] != measured:
        raise ValueError("Different source measurement for phase probe")
    positions = []
    for field in ("earlier", "original", "later"):
        value = entry[field]
        if value is None:
            continue
        frame = _integer(value)+window['start']
        if not window['start'] <= frame < window['stop']:
            raise ValueError("Phase observation outside source context")
        positions.append(frame)
    return positions, entry["status"]


def precision_report(passes, probe, rate, *, beats_per_bar=4):
    """Check the full time range of corroborating observations, not two radii.

    At least four of five distinct contexts must agree. Two extra phase
    probes of the first context never count as additional contexts. The
    published majority timestamp must itself be inside the joint span.
    """
    if len(passes) < 5:
        return dict(status="insufficient_contexts", contexts=len(passes))
    regular = context_consensus(passes, rate, beats_per_bar=beats_per_bar)
    narrow = context_consensus(passes, rate, beats_per_bar=beats_per_bar, max_span_us=250)
    if probe is None or probe.get("status") == "insufficient_margin":
        return dict(status="missing_phase_evidence", contexts=len(passes))
    source = passes[0]
    shift = round(.010375*rate)
    if (probe.get("status") != "measured" or probe["rate"] != rate
            or probe.get("window_start_frame", source["start"]) != source["start"]
            or probe.get("shift_samples") != [-shift, shift]
            or len(probe["cells"]) != len(regular)):
        raise ValueError("Wrong phase clock")
    windows = {p["start"]: p for p in passes}
    required = (4*len(passes)+4)//5
    cells = []
    for i, (main, exact) in enumerate(zip(regular, narrow)):
        tested, status = _probe_frames(probe, source, i)
        times = [start+windows[start]["rows"][i]["frame"] for start in exact.get("starts", [])]
        centre = main["frame"]
        span = bounds = None
        if centre is None:
            state = "no_consensus"
        elif len(times) < required:
            state = "insufficient_repeats"
        elif status != "stable" or len(tested) != 3:
            state = "phase_unverified"
        else:
            values = [*times, *tested, centre]
            bounds = [int(min(values)), int(max(values))]
            span = bounds[1]-bounds[0]
            state = ("same_sample" if not span else
                     "within_250us" if span*1000000 <= 250*rate else "combined_spread")
        cells.append(dict(slot=i, bar=main["bar"], beat=main["beat"], subdivision=i%4,
                          guide=main["guide"], frame=centre, votes=len(times), status=state,
                          phase=status, span_samples=span, corroborating_frames=bounds,
                          span_us=None if span is None else span*1.e6/rate))
    bounds = [4*(k*(len(cells)//4)//3) for k in range(4)]
    return dict(status="measured", contexts=len(passes), required_contexts=required,
                rate=rate, limit_us=250, cells=cells, summary=_summary(cells),
                per_division=[_summary(cells[i::4]) for i in range(4)],
                thirds=[dict(first_slot=u, end_exclusive=v, **_summary(cells[u:v]),
                             per_division=[_summary(cells[u+i:v:4]) for i in range(4)])
                        for u,v in zip(bounds, bounds[1:])],
                scope="source repeatability across contexts and phase, not absolute accuracy")
