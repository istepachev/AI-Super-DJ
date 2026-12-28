"""Cross-check a repeated timbre against tempo measured from stereo audio.

This is an advisory clock for an observed pattern, not a beat detector.
Each prediction excludes the bars it is asked to predict from both fits.
"""
from fractions import Fraction
from statistics import median

from .pulse_companions import _events, _integer
from .pulse_drift import texture_drift
from .pulse_spacing import _summary


def _links(records, quarter, rate, meter):
    found = {}
    for link in records:
        i, j = (_integer(link[s]) for s in ("first", "second"))
        if (j-i not in (meter, 2*meter, 4*meter, 8*meter) or j >= len(quarter)
                or (i, j) in found or _integer(link["guide_gap"]) != quarter[j]-quarter[i]):
            raise ValueError("Mismatched or duplicate interval")
        lags = list(link["lags"])
        all_lags = list(link.get("corroboration", lags))
        if (len(lags) != 4 or len(all_lags) not in (4, 8) or all_lags[:4] != lags
                or any(type(v) is not int or abs(v)*1000 >= 95*rate for v in all_lags)
                or (max(all_lags)-min(all_lags))*4000 > rate):
            raise ValueError("Unverified repeated interval")
        found[i, j] = link
    return list(found.values())


def _fit_pattern(points, links, meter, excluded):
    # All notes of a held-out bar stay together. Bar pairs linking the
    # training and validation bars do not contribute even indirectly.
    pairs = {}
    for link in links:
        i, j = link["first"], link["second"]
        u, v = i//meter, j//meter
        if u in excluded or v in excluded or u%2 != v%2:
            continue
        delays = link.get("corroboration", link["lags"])
        pairs.setdefault((u, v), []).append(
            Fraction(link["guide_gap"]+median([Fraction(d) for d in delays]), j-i))
    if len(pairs) < 2:
        return None
    period = median([median(distances) for distances in pairs.values()])
    # One phase vote per training bar even in a dense passage.
    bars = {}
    for beat, frame, _, _ in points:
        if beat//meter not in excluded:
            bars.setdefault(beat//meter, []).append(frame-beat*period)
    if len(bars) < 3:
        return None
    phase = median([median(group) for group in bars.values()])
    return period, phase


def _proposal(points, links, rate, meter, subdivision):
    bars = sorted({q//meter for q, *_ in points})
    errors = []
    predictions = []
    for withheld in (set(bars[::2]), set(bars[1::2]), set()):
        fit = _fit_pattern(points, links, meter, withheld)
        if fit is None:
            return dict(status="insufficient_disjoint_evidence")
        period, phase = fit
        for beat, _, lo, hi in points:
            if withheld and beat//meter not in withheld:
                continue
            at = phase+period*beat
            errors.append(max(abs(lo-at), abs(hi-at), abs(lo-round(at)), abs(hi-round(at))))
        predictions.append(fit)
    first, last = points[0][0], points[-1][0]
    for q in (first, last):
        values = [phase+period*q for period, phase in predictions]
        errors.append(max(values)-min(values))
    largest = max(errors)
    detail = dict(max_error_us=float(largest*1_000_000/rate), checked=len(points))
    if largest*4000 > rate:
        return dict(detail, status="phase_disagreement")
    period, phase = predictions[-1]
    # The origin denotes the pattern itself, even when it strikes on
    # a subdivision. Do not extrapolate an earlier first quarter.
    frames = [round(phase+period*Fraction(i, 4)) for i in range(4*first, 4*last+1)]
    if not frames or frames[0] < 0:
        return dict(detail, status="out_of_range")
    return dict(detail, status="review_pattern", first_slot=4*first+subdivision,
                period_samples=float(period), guide_frames=frames)


def review_phase(guides, rows, links, rate, *, beats_per_bar):
    """Supply original subdivision guides and reports for that same clock.

    Return advisory guides only between observed contacts. No attack,
    meter or instrument is inferred from an intermediate guide.
    """
    rate, meter = _integer(rate), _integer(beats_per_bar)
    if not 16000 <= rate <= 192000 or meter not in (3, 4):
        raise ValueError("Invalid sample rate or meter")
    try:
        g = [_integer(q) for q in guides]
        if (not g or len(g)%4 or
                any((v-u)*1000 < 60*rate for u, v in zip(g, g[1:]))):
            raise ValueError("Invalid subdivision clock")
        records = list(rows)
        events = _events(records, rate, patterned=True)
        if any(i >= len(g) or g[i] != z[0] for (i, _), z in events.items()):
            raise ValueError("Pattern belongs to a different clock")
        intervals = _links(links, g[::4], rate, meter)
    except (KeyError, TypeError) as exc:
        raise ValueError("Invalid pattern or spacing reports") from exc
    spacing = _summary(intervals, rate, meter)
    drift = texture_drift(records, rate, beats_per_bar=meter)
    results = []
    has_guides = False
    for group in drift["groups"]:
        m, part = group["model"], group["subdivision"]
        summary = dict(model=m, subdivision=part, texture=group["status"])
        if spacing["status"] != "drift" or group["status"] != "drift":
            candidate = dict(status="no_joint_drift")
        elif (drift["opposing_directions"] or
              any(d*group["change_us"] <= 0 for d in spacing["period_changes"])):
            candidate = dict(status="opposite_direction")
        else:
            points = sorted((i//4, frame, lo, hi)
                            for (i, model), (_, frame, lo, hi) in events.items()
                            if model == m and i%4 == part)
            candidate = _proposal(points, intervals, rate, meter, part)
            if "guide_frames" in candidate:
                has_guides = True
        results.append(dict(summary, **candidate))
    return dict(advisory_only=True, spacing=spacing["status"], patterns=results,
                conflicting_slots=_conflicts(results, rate), review_tempo=has_guides)


def _conflicts(results, rate):
    positions = {}
    for model in results:
        if "first_slot" in model:
            for i, t in enumerate(model["guide_frames"], model["first_slot"]):
                positions.setdefault(i, []).append(t)
    return sorted(i for i, v in positions.items() if (max(v)-min(v))*4000 > rate)


def compare_phases(guides, by_component, links, rate, *, beats_per_bar):
    """Preserve different attack phases at a common measured period."""
    if not isinstance(by_component, dict) or set(by_component) not in (
            {"mid", "side"}, {"left", "right"}):
        raise ValueError("Specify a stereo pair of texture reports")
    try:
        g, distances = list(guides), list(links)
    except TypeError as exc:
        raise ValueError("Invalid source clock or interval list") from exc
    groups = {c: review_phase(g, data, distances, rate, beats_per_bar=beats_per_bar)
              for c, data in by_component.items()}
    parts = [s for rows in groups.values() for s in rows["patterns"]]
    return dict(advisory_only=True, components=groups, conflicting_slots=_conflicts(parts, rate),
                review_tempo=any(v["review_tempo"] for v in groups.values()))
