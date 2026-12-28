"""Preserve actual mixed-front evidence and avoid provably futile rechecks.

These helpers concern a particular rendered overlap. Neither a missed match
nor a conflicting timing in that overlap identifies an individual bad file.
"""
from __future__ import annotations

from math import isfinite


def fixed_delay_refusal(rows, centres, observable, required, *, allow_residual, attempt):
    """Can the next view never change the first refusal?

    A fresh estimate can replace an ineligible measurement or a weak, late
    match. A match with correlation >= .90 that contradicts the shared
    clock is deliberately immutable. Act only after every native position
    is measured, including all mandatory ones. The ordinary verifier still
    raises the original exception with its original tolerance and ordering.
    """
    if len(centres) != len(rows) or not set(required) <= set(observable):
        return False
    eligible = {t for t, r in zip(centres, rows) if r["eligible"]}
    if not set(observable) <= eligible:
        return False
    for t, row in zip(centres, rows):
        if t not in observable:
            continue
        if not row["eligible"]:
            return False
        delay = row["time"] - .2 - t
        if not isfinite(delay):
            return False
        if abs(delay) <= .003:
            continue
        correlation = row.get("template_correlation", 0)
        if not isfinite(correlation) or correlation < .90:
            return False
        # The final acceptance test rounds signed delays to nine places.
        error = abs(round(delay, 9))
        if error > .003 and (not allow_residual or attempt or error > .006):
            return True
    return False


def coverage_refusal(role, band, centres, observable, required, measured,
                     minimum, sample_rate, *, attempt, used_fresh):
    """Attach the unresolved sample locations without changing fallback routing."""
    observed = {r["seconds"] for r in measured}
    verified = observed & observable
    mandatory = required - observed
    if mandatory:
        message = ("Known native initial fronts remain unverified in the actual blend"
                   if role.endswith(":initial_front") else
                   "Recovered bass attacks remain unverified in the actual blend")
    elif len(verified) < minimum:
        message = "Combined percussion fronts remain unverified"
    else:
        return None

    def frames(values):
        return [int(round(float(t)*sample_rate)) for t in sorted(values)]

    failure = ValueError(message + "; review the source window")
    failure.evidence = dict(
        stage="actual combined percussion coverage", role=role,
        attack_band_hz=[float(f) for f in band], sample_rate=int(sample_rate),
        attempt=int(attempt), used_fresh_estimate=bool(used_fresh),
        coverage_minimum_matches=int(minimum),
        observed_native_unique_events=len(verified),
        audible_source_events=len(centres),
        observable_frames=frames(observable),
        verified_frames=frames(verified),
        missing_observable_frames=frames(observable - observed),
        missing_required_frames=frames(mandatory),
        ambiguous_native_frames=frames(set(centres) - observable),
        source_failure_ownership_assigned=False,
        scope="frames relative to actual overlap start, no failed source inferred",
    )
    return failure
