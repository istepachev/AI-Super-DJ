"""Identify accumulating offset before committing to a transition clock.

This is a test of the spacing of repeated source events. A constant delay,
a syncopation or two different attacks on a pulse do not justify changing
tempo. No detected phase is converted into a drum or a new clock.
"""
from fractions import Fraction
from statistics import median

from .pulse_companions import _events, _integer


def _fit(samples, field):
    # Bound the cost of the Theil-Sen fit on long recordings. Check *all*
    # out-of-fold time bounds below, including observations not used to fit.
    if len(samples) > 80:
        samples = [samples[round(j*(len(samples)-1)/79)] for j in range(80)]
    points = [(row[0], row[field]) for row in samples]
    slope = median([Fraction(y2-y, x2-x) for j, (x, y) in enumerate(points)
                    for x2, y2 in points[j+1:]])
    return slope, median([y-x*slope for x, y in points])


def _assess(points, rate, meter):
    bars = sorted({q//meter for q, *_ in points})
    first, last = points[0][0], points[-1][0]
    summary = dict(events=len(points), bars=len(bars), first_quarter=first, last_quarter=last)
    if len(bars) < 6:
        return dict(summary, status="few_bars")
    # Never divide one bar between estimation and validation. Split the
    # observed bars, not the clock parity (a sound can recur on alternate bars).
    even = set(bars[::2])
    held = []
    changes = []
    for keep in (False, True):
        group = [row for row in points if (row[0]//meter in even) == keep]
        slope, phase = _fit(group, 1)
        changes.append(slope*(last-first))
        for q, _, low, high, *_ in points:
            if (q//meter in even) != keep:
                proposed = q*slope+phase
                held.append(max(abs(low-proposed), abs(high-proposed)))
    drift, intercept = _fit(points, 1)
    guide_period, _ = _fit(points, 4)
    signal_period, _ = _fit(points, 5)
    if guide_period <= 0 or signal_period <= 0:
        raise ValueError("Non-increasing source times")
    predicted = drift*(last-first)
    summary.update(samples_per_quarter=float(drift),
                   change_us=float(predicted*1_000_000/rate),
                   first_offset_us=float((first*drift+intercept)*1_000_000/rate),
                   guide_bpm=float(60*rate/guide_period), pattern_bpm=float(60*rate/signal_period),
                   held_out=len(held), max_prediction_us=float(max(held)*1_000_000/rate),
                   fold_changes_us=[float(q*1_000_000/rate) for q in changes])
    if max(held)*1_000_000 > 250*rate:
        # A long run can accumulate a large error even if the offset of a
        # single hit is not predictable to 250 us. Flag only the direction
        # when both slopes still exceed 3 ms after allowing for the worst
        # held-out error at both ends. Never report precise phase in this case.
        if all((abs(q)-2*max(held))*1_000_000 > 3000*rate and
               q*predicted > 0 for q in changes):
            return dict(summary, status="recheck_spacing")
        return dict(summary, status="inconsistent")
    # A shift must exceed two measurement tolerances on both validation
    # folds. Do not extrapolate into gaps or out to the file ends.
    if all(abs(q)*1_000_000 > 500*rate and q*predicted > 0 for q in changes):
        return dict(summary, status="drift")
    return dict(summary, status="no_confirmed_drift")


def texture_drift(cells, rate, *, beats_per_bar):
    """Test one texture search on one recording. Times are native samples.

    Quarter numbering starts at zero. Compare like subdivisions only and
    retain the whole uncertainty range of every observation on validation.
    This is a warning to revisit the tempo, never a rejection or acceptance.
    """
    rate, meter = _integer(rate), _integer(beats_per_bar)
    if not 16000 <= rate <= 192000 or meter not in (3, 4):
        raise ValueError("Invalid sample rate or meter")
    groups, ticks = {}, {}
    try:
        observations = _events(cells, rate, patterned=True)
    except TypeError as exc:
        raise ValueError("Invalid measured source events") from exc
    for (slot, model), (guide, frame, start, end) in observations.items():
        if ticks.setdefault(slot, guide) != guide:
            raise ValueError("Conflicting source clocks")
        row = (slot//4, frame-guide, start-guide, end-guide, guide, frame)
        groups.setdefault((model, slot % 4), []).append(row)
    sequence = [ticks[s] for s in sorted(ticks)]
    if any(v <= u for u, v in zip(sequence, sequence[1:])):
        raise ValueError("Non-increasing source guides")
    records = []
    for (model, part), entries in sorted(groups.items()):
        entries.sort()
        if any(f[5] >= g[5] for f, g in zip(entries, entries[1:])):
            raise ValueError("Non-increasing source landmarks")
        records.append(dict(model=model, subdivision=part, **_assess(entries, rate, meter)))
    drifts = [row for row in records if row["status"] in ("drift", "recheck_spacing")]
    return dict(groups=records, review_tempo=bool(drifts), advisory_only=True,
                opposing_directions=len({r["change_us"] > 0 for r in drifts}) > 1)
