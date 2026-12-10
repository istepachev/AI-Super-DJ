"""Optimistic structural capacity of an ordinary automatic SYNC programme.

Every bound relaxes the real ordering/adjacency search. A shortage is therefore
independent of how many proposals the planner has tried. Passing the bound is
only inconclusive: no accepted transition, audio result, or set is implied.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from math import ceil, floor, isfinite

import numpy as np

from .playtime_policy import TOLERANCE_SECONDS
from .render import RenderError, _beat_window, _grid, _local_validation_possible, _local_window_evidence
from .rhythm import BassWindows


AUTOMATIC_BARS = (8, 16, 32)
BEAT_INTERVAL_TOLERANCE = .15
MINIMUM_BODY_SECONDS = 8.
FULL_DECK_SECONDS = 300.


@dataclass(frozen=True)
class SourceCapacity:
    identity: str
    first_seconds: float
    middle_seconds: float
    last_seconds: float
    evidence: str


@dataclass(frozen=True)
class CapacityReport:
    applicable: bool
    proved_shortage: bool
    reason: str
    maximum_normal_slots: int | None = None
    maximum_track_count: int | None = None
    maximum_seconds: float | None = None
    shortfall_seconds: float | None = None
    requested_minimum_seconds: float | None = None
    source_count: int = 0
    source_bounds: tuple[SourceCapacity, ...] = ()

    def as_dict(self):
        return asdict(self)


def _number(value):
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if isfinite(result) and not isinstance(value, bool) else None


def _positive(value):
    number = _number(value)
    return number if number is not None and number > 0 else None


def _optimistic(identity, duration, tempo_ratio, sample_rate, evidence):
    """Use a certified complete-source duration upper bound, or a full cap.

    Let T be the nominal source bar length and n,m the two stock overlaps.
    Their source lengths are at least .85*n*T and .85*m*T. An arbitrarily
    favourable neighbour can make incoming output at most
    (2*r/(1+r))*n*T, where r is the endpoint tempo ratio cap. The body is
    at least eight seconds. Combining these inequalities eliminates T and
    bounds the maximum possible chapter independently of the unknown BPM.
    A final track needs no outgoing overlap, while a first track has no
    incoming stretch. Unknown container durations are never trusted here.
    """
    ceiling = FULL_DECK_SECONDS + TOLERANCE_SECONDS
    if duration is None:
        return SourceCapacity(identity, ceiling, ceiling, ceiling, evidence)
    native_min = 1. - BEAT_INTERVAL_TOLERANCE
    incoming_max = 2. * tempo_ratio / (1. + tempo_ratio)
    duration = max(0., duration)
    interior_gain = max(0., *((incoming_max*n-native_min*(n+m))/(native_min*(n+m))
                              for n in AUTOMATIC_BARS for m in AUTOMATIC_BARS))
    final_gain = max(0., incoming_max/native_min-1.)
    body_budget = max(0., duration-MINIMUM_BODY_SECONDS)
    rounding = 1./sample_rate
    return SourceCapacity(identity, min(ceiling, duration+rounding),
                          min(ceiling, duration+interior_gain*body_budget+rounding),
                          min(ceiling, duration+final_gain*body_budget+rounding), evidence)


def _profile_for(record, profile):
    """An absent, malformed or differently bound measurement expands the bound."""
    if not isinstance(profile, Mapping) or profile.get('executed') is not True:
        return None
    provenance = record.get('provenance')
    digest = provenance.get('source_sha256') if isinstance(provenance, Mapping) else None
    if not digest or profile.get('source_sha256') != digest:
        return None
    rows = profile.get('rows')
    if not isinstance(rows, (list, tuple)) or len(rows) != len(record['beats']):
        return None
    if _number(profile.get('reference_dbfs')) is None or _number(profile.get('threshold_dbfs')) is None:
        return None
    for row, beat in zip(rows, record['beats']):
        if not isinstance(row, Mapping):
            return None
        start, end, value = (_number(row.get(k)) for k in ('time', 'end', 'bass_dbfs'))
        measured_beat = _number(beat)
        if (start is None or end is None or value is None or measured_beat is None
                or abs(start-measured_beat) > 1e-8 or end < start):
            return None
    return BassWindows(profile)


def _source_capacity(identity, record, profile, tempo_ratio, sample_rate):
    duration = _positive(record.get('duration', record.get('duration_seconds')))
    bpm = _positive(record.get('bpm'))
    # Only complete analysis records supply meaningful negative grid evidence.
    # Otherwise permit the entire deck; a parse/measurement failure is not
    # evidence of too little music.
    if (duration is None or bpm is None or not isinstance(record.get('grid'), Mapping)
            or not isinstance(record.get('grid_status'), str)
            or _number(record.get('grid_confidence')) is None
            or not isinstance(record.get('beats'), (list, tuple))
            or not isinstance(record.get('downbeats'), (list, tuple))):
        return _optimistic(identity, None, tempo_ratio, sample_rate, 'incomplete_analysis')
    try:
        grid = _grid(record, .75)
        if any(len(values) and (values[0] < -1e-8 or values[-1] > duration+TOLERANCE_SECONDS)
               for values in (grid[2], grid[3])):
            return _optimistic(identity, None, tempo_ratio, sample_rate, 'unusable_analysis_metadata')
        bass = _profile_for(record, profile)
        evidence = 'stock_grid_and_bass' if bass is not None else 'stock_grid_only_optimistic_bass'
        if not grid[0] and not _local_validation_possible(record, grid):
            # Missing metrical evidence and measured failure differ. If there
            # is no complete declaration, keep this source optimistically.
            details = record['grid']
            if (record['grid_status'] not in {'reviewed','model_predicted','imported_unreviewed'}
                    or not any(k in details for k in ('meter','meter_declared','metrical_decode')) and not record.get('meter')):
                return _optimistic(identity, None, tempo_ratio, sample_rate, 'incomplete_grid')
            return SourceCapacity(identity, 0., 0., 0., evidence)
        heads, tails = {}, {}
        for count in AUTOMATIC_BARS:
            # Equivalent to compact.arrange_sync's stock bar-window scan.
            for index in range(len(grid[3])-count):
                try:
                    window = _beat_window(grid[2], grid[3], index, count, bpm, sample_rate, grid[4])
                    times = window.times
                    if np.max(np.abs(np.diff(times)/(60./bpm)-1.)) > BEAT_INTERVAL_TOLERANCE:
                        continue
                    local = _local_window_evidence(record, grid[2], window)
                    if not grid[0] and (not local['strong_local_neural_evidence'] or local['local_timing_confidence'] < .75):
                        continue
                except RenderError:
                    continue
                start, end = float(times[0]), float(times[-1])
                span = end-start
                # The actual planner imposes the same source-only bass gates
                # on each automatic entry/exit. No profile means no exclusion.
                if (bass is None or bass.support(start+.40*span,end) >= .80
                        and bass.support(start+.48*span,start+.70*span) >= .80
                        and bass.weak_gap(start+.48*span,start+.70*span) <= .80):
                    heads[count] = min(heads.get(count, end), end)
                if (bass is None or bass.support(start,start+.65*span) >= .80
                        and bass.support(start+.40*span,start+.60*span) >= .80
                        and bass.weak_gap(start+.40*span,start+.60*span) <= .80):
                    tails[count] = max(tails.get(count, start), start)
        # Relax adjacency: every deck may independently have the slowest
        # possible incoming neighbour and fastest possible outgoing neighbour.
        # Ceil/floor rather than round keep the bound valid at sample precision.
        incoming = {n: ceil(4*n*120/(bpm+bpm/tempo_ratio)*sample_rate)/sample_rate for n in heads}
        outgoing = {n: floor(4*n*120/(bpm+bpm*tempo_ratio)*sample_rate)/sample_rate for n in tails}
        cap = FULL_DECK_SECONDS + TOLERANCE_SECONDS
        first = max([0., *(min(cap-outgoing[n], end) for n,end in tails.items()
                            if end >= MINIMUM_BODY_SECONDS)])
        middle = max([0., *(min(cap-outgoing[m], end-start+incoming[n])
                             for n,start in heads.items() for m,end in tails.items()
                             if end-start >= MINIMUM_BODY_SECONDS)])
        last = max([0., *(min(cap, duration-start+incoming[n]) for n,start in heads.items()
                           if duration-start >= MINIMUM_BODY_SECONDS)])
        return SourceCapacity(identity, first, middle, last, evidence)
    except (RenderError, ValueError, TypeError, KeyError, IndexError, OverflowError, AttributeError):
        return _optimistic(identity, None, tempo_ratio, sample_rate, 'unusable_analysis_metadata')


def assess_capacity(records, profiles, request, *, remaining_durations=(),
                    remaining_durations_are_upper_bounds=False, pool_complete=False,
                    sample_rate=48000, tempo_ratio=1.4, automatic=True,
                    custom_geometry=False, long_play=False, first_id=None, last_id=None,
                    expected_pool_size=None):
    """Prove structural shortage for the entire eligible stock candidate pool.

    ``profiles`` maps record IDs to actual planner bass measurements. Remaining
    sources may be a mapping of IDs to certified duration upper bounds (a
    mapping value with ``upper_seconds``), or a sequence of values. Ordinary
    raw numbers are only used as bounds with the explicit certification flag.

    Fixed chapter count and endpoint identities narrow the relaxed search.
    Other ordinary route locks are ignored, which only enlarges its capacity;
    callers must declare custom overlap or playback rules to disable this
    stock-specific proof. ``pool_complete`` certifies no eligible source is
    missing, not that every source has already been acoustically analyzed.
    ``expected_pool_size`` checks this assertion against the current playlist
    and its backlog, including admitted but as yet unanalyzed reserves.
    """
    if hasattr(request, 'as_dict'):
        request = request.as_dict()
    if (not automatic or custom_geometry or long_play or not isinstance(request, Mapping)
            or request.get('automatic_selection') is False or request.get('allow_long_play')
            or request.get('transition_overrides')):
        return CapacityReport(False, False, 'custom_or_nonautomatic_geometry')
    if not pool_complete:
        return CapacityReport(False, False, 'eligible_pool_incomplete')
    if not isinstance(profiles, Mapping):
        profiles = {}
    tempo_ratio = _positive(tempo_ratio)
    sample_rate = _positive(sample_rate)
    required = _positive(request.get('minimum_seconds'))
    fraction = _positive(request.get('minimum_ordinary_fraction', .8))
    ordinary_range = request.get('ordinary_range_seconds')
    chapter_range = request.get('chapter_range_seconds')
    if (tempo_ratio is None or tempo_ratio < 1. or sample_rate is None or sample_rate < 8000
            or required is None or fraction is None or fraction > 1.
            or not isinstance(ordinary_range, (list, tuple)) or tuple(ordinary_range) != (180.,240.)
            or not isinstance(chapter_range, (list, tuple)) or tuple(chapter_range) != (120.,300.)):
        return CapacityReport(False, False, 'nonstock_or_missing_request_geometry')
    max_exceptions = request.get('max_chapter_exceptions')
    count = request.get('explicit_count')
    if (max_exceptions is not None and (type(max_exceptions) is not int or max_exceptions < 0)
            or count is not None and (type(count) is not int or count < 2)):
        return CapacityReport(False, False, 'invalid_pacing_constraints')
    bounds = []
    occupied = set()
    if (not isinstance(records, Iterable) or isinstance(records, (str, bytes, Mapping))
            or not isinstance(remaining_durations, Iterable) or isinstance(remaining_durations, (str, bytes))):
        return CapacityReport(False, False, 'missing_candidate_pool')
    for record in records:
        if not isinstance(record, Mapping) or not record.get('id'):
            return CapacityReport(False, False, 'missing_record_identity')
        identity = str(record['id'])
        if identity in occupied or record.get('playback_intent') is not None:
            return CapacityReport(False, False, 'duplicate_identity_or_custom_playback')
        occupied.add(identity)
        bounds.append(_source_capacity(identity, record, profiles.get(identity), tempo_ratio, sample_rate))
    remaining = (remaining_durations.items() if isinstance(remaining_durations, Mapping)
                 else ((f'unmeasured_{i}', v) for i,v in enumerate(remaining_durations)))
    for identity, value in remaining:
        identity = str(identity)
        if identity in occupied:
            return CapacityReport(False, False, 'duplicate_remaining_identity')
        occupied.add(identity)
        duration = (_positive(value.get('upper_seconds')) if isinstance(value, Mapping)
                    else _positive(value) if remaining_durations_are_upper_bounds else None)
        bounds.append(_optimistic(identity, duration, tempo_ratio, sample_rate,
                                  'certified_duration_upper_bound' if duration is not None else 'unmeasured_optimistic_deck'))
    bounds = tuple(bounds)
    # The automatic playlist may already list admitted reserves which have
    # not reached its durable analysis checkpoint. Count those as missing
    # unless the caller represented them as optimistic remaining sources.
    declared = request.get('source_probes')
    backlog = request.get('remaining_paths')
    declared_paths = {str(r['path']) for r in declared
                      if isinstance(r, Mapping) and r.get('path')} if isinstance(declared, (list, tuple)) else set()
    if isinstance(backlog, (list, tuple)):
        declared_paths.update(str(p) for p in backlog)
    if len(declared_paths) > len(bounds) or (expected_pool_size is not None and
            (type(expected_pool_size) is not int or expected_pool_size != len(bounds))):
        return CapacityReport(False, False, 'eligible_pool_identity_missing',source_count=len(bounds),source_bounds=bounds)
    first_id = str(first_id) if first_id is not None else None
    last_id = str(last_id) if last_id is not None else None
    if (first_id is not None and first_id not in occupied or last_id is not None and last_id not in occupied
            or first_id is not None and first_id == last_id):
        return CapacityReport(False, False, 'unknown_or_conflicting_fixed_endpoints',source_count=len(bounds),source_bounds=bounds)
    normal_low, normal_high = 180.-TOLERANCE_SECONDS, 240.+TOLERANCE_SECONDS
    chapter_low, chapter_high = 120.-TOLERANCE_SECONDS, 300.+TOLERANCE_SECONDS
    maximum_normal = maximum_tracks = 0
    maximum_seconds = 0.
    for first in bounds:
        if first_id is not None and first.identity != first_id or first.first_seconds < chapter_low:
            continue
        for last in bounds:
            if (first.identity == last.identity or last_id is not None and last.identity != last_id
                    or last.last_seconds < chapter_low):
                continue
            values = [min(chapter_high, source.first_seconds if source is first else
                          source.last_seconds if source is last else source.middle_seconds) for source in bounds]
            ordinary = sorted((min(normal_high, x) for x in values if x >= normal_low), reverse=True)
            n = len(ordinary)
            exceptions = min(len(values), floor(n*(1.-fraction)/fraction+1e-9))
            if max_exceptions is not None:
                exceptions = min(exceptions, max_exceptions)
            # A long exception replaces an already-counted normal contribution;
            # a short one can contribute its entire upper duration.
            gains = sorted((x-normal_high if x > normal_high else x if chapter_low <= x < normal_low else 0.
                            for x in values), reverse=True)
            possible_tracks = n+min(exceptions, sum(chapter_low <= x < normal_low for x in values))
            maximum_normal = max(maximum_normal, n)
            maximum_tracks = max(maximum_tracks, possible_tracks)
            # An explicit count further limits the optimistic base but not the
            # exception gain. Counting an unused endpoint or a gain from an
            # omitted normal can only make this bound larger, never smaller.
            base = sum(ordinary if count is None else ordinary[:count])
            total = base+sum(gains[:exceptions if count is None else min(exceptions,count)])
            if count is not None:
                total = min(total,count*chapter_high)
            maximum_seconds = max(maximum_seconds, total)
    # Round upwards so reports and comparisons cannot turn a near-boundary
    # floating representation into a false refusal.
    maximum_seconds = ceil(maximum_seconds*1e6)/1e6
    shortfall = max(0., required-maximum_seconds)
    count_short = count is not None and count > maximum_tracks
    shortage = shortfall > 1e-6 or count_short
    reason = ('stock_source_geometry_capacity_shortage' if shortage else
              'optimistic_capacity_does_not_prove_a_shortage')
    return CapacityReport(True, shortage, reason, maximum_normal, maximum_tracks,
                          maximum_seconds, shortfall, required, len(bounds), bounds)
