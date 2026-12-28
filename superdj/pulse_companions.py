"""Preserve repeated offsets between two different sounds on one pulse.

The second sound is an observed stereo landmark. If a primary is absent,
report only a relative placement of the secondary. Never populate a missing
kick or change a source clock. This is for review and preflight only.
"""
from numbers import Integral
from statistics import median


def _integer(value):
    if not isinstance(value, Integral) or isinstance(value, bool) or value < 0:
        raise ValueError("Expected nonnegative sample indices")
    return int(value)


def _events(rows, rate, *, patterned=False):
    by_key = {}
    for row in rows:
        try:
            slot, guide, frame = (_integer(row[k]) for k in ("slot", "guide", "frame"))
            start, end = map(_integer, row["corroborating_frames"])
            model = _integer(row["model"]) if patterned else None
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Expected measured source events and bounds") from exc
        if not start <= frame <= end or (end-start)*1_000_000 > 250*rate:
            raise ValueError("Unverified event time")
        if (slot, model) in by_key:
            raise ValueError("One timing per model and source slot is required")
        by_key[slot, model] = (guide, frame, start, end)
    return by_key


def companion_offsets(primary, patterns, rate, *, beats_per_bar):
    """Use other bars of this recording to test the relative time of a pattern.

    Inputs are the bass_phase rows of bass_taps and cells of a single
    recurring_texture call for the same recording and exact guides. Models
    have meaning only within that call. Only include independently validated
    source times. Do not mix multiple windows or clock origins here.
    """
    rate, meter = _integer(rate), _integer(beats_per_bar)
    if not 16000 <= rate <= 192000 or meter not in (3, 4):
        raise ValueError("Invalid sample rate or meter")
    width = 4*meter
    beats = _events(primary, rate)
    observations = _events(patterns, rate, patterned=True)
    offsets = {}
    guides = {k: row[0] for (k, _), row in beats.items()}
    for (slot, model), (guide, frame, start, end) in observations.items():
        if guides.setdefault(slot, guide) != guide:
            raise ValueError("Source guides disagree")
        hit = beats.get((slot, None))
        if hit is None:
            continue
        _, peak, low, high = hit
        offsets.setdefault((model, slot % 4), []).append(
            (slot, frame-peak, start-high, end-low))
    ordered = [guides[k] for k in sorted(guides)]
    if any(b <= a for a, b in zip(ordered, ordered[1:])):
        raise ValueError("Expected increasing source clock positions")

    cells, skipped = [], []
    for (slot, model), (guide, frame, start, end) in sorted(observations.items()):
        group = offsets.get((model, slot % 4), [])
        peers = [p for p in group if p[0]//width != slot//width]
        bars = len({p[0]//width for p in peers})
        paired = beats.get((slot, None))
        row = dict(slot=slot, guide=guide, model=model, frame=frame, bars=bars,
                   primary_frame=paired[1] if paired else None)
        if bars < 4 or min(abs(t[0]-slot) for t in peers) > 2*width:
            skipped.append(dict(row, reason="insufficient_nearby_bars"))
            continue
        # The held-out bar can never move the reference. If a local pair
        # exists, include its full uncertainty in the rejection check.
        low = min(p[2] for p in peers)
        high = max(p[3] for p in peers)
        reference = int(round(median(p[1] for p in peers)))
        if paired:
            delay = frame-paired[1]
            lo, hi = min(low, start-paired[3]), max(high, end-paired[2])
        else:
            delay = reference
            lo, hi = low, high
        if ((hi-lo)*1_000_000 > rate*250 or
                lo*hi <= 0 or min(abs(lo), abs(hi))*1000 < 3*rate or
                max(abs(lo), abs(hi))*1000 > 50*rate):
            skipped.append(dict(row, reason="ambiguous_separation", interval=[lo, hi]))
            continue
        # For an absent primary include the local measurement uncertainty
        # as well as that of the relative phase established on other bars.
        spread = hi-lo if paired else (hi-lo)+(end-start)
        if spread*1_000_000 > rate*250:
            skipped.append(dict(row, reason="uncertain_prediction"))
            continue
        cells.append(dict(row, reference=reference, relative_samples=delay,
                          interval=[lo, hi], uncertainty_samples=spread,
                          peers=sorted(p[0] for p in peers),
                          kind="observed_pair" if paired else "secondary_only"))
    return dict(cells=cells, skipped=skipped, advisory_only=True, sample_rate=rate,
                beats_per_bar=meter)
