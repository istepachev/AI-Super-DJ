"""Order native-deck correction candidates by retained physical evidence.

A lower maximum delay is useful only after the immutable native observation
contract is covered. This module does not relax or replace the final native,
paired or actual mixed-wave gates.
"""
from __future__ import annotations

import math


def observation_key(point):
    return (point['role'], point['beat'], point.get('view'))


def pcm_front_error(point):
    if point.get('view') != 'pcm_initial_front':
        return None
    observed = point.get('observed_output_frame')
    expected = point.get('expected_output_frame')
    if type(observed) is int and type(expected) is int:
        return observed - expected
    return None


def improves_pcm_fronts(warp, before, after):
    """Accept only independently verified PCM with no lost or regressed front."""
    from .native_onset_grid import REFERENCE_RATE

    if not native_candidate_state(warp, after)['native_candidate_eligible']:
        return False
    previous = {observation_key(point): point for point in before['measured']}
    observed = {observation_key(point): point for point in after['measured']}
    if not previous.keys() <= observed.keys():
        return False
    improved = False
    for key, point in previous.items():
        new_point = observed[key]
        error = pcm_front_error(point)
        if error is None:
            if abs(new_point['delay_seconds']) - abs(point['delay_seconds']) > 1 / REFERENCE_RATE + 1e-12:
                return False
            continue
        new_error = pcm_front_error(new_point)
        if (new_error is None or point['expected_output_frame'] != new_point['expected_output_frame']
                or abs(new_error) > abs(error)):
            return False
        improved |= abs(new_error) < abs(error)
    return improved


def native_candidate_state(warp, audit, *, tolerance_seconds=.003):
    from .source_observability import required_bass_views
    from .integrity import _timing_limit_exceeded

    measured = audit.get('measured') or []
    maximum = audit.get('maximum_measured_drift_seconds')
    observed = set()
    witness_observed=set()
    clocks = [1.]
    delays = []
    ordinary_delays=[];witness_delays=[]
    for point in measured:
        value = float(point['delay_seconds'])
        if not math.isfinite(value):
            raise ValueError('Nonfinite measured native attack delay')
        key=observation_key(point);observed.add(key)
        if point.get('witness_only'):
            witness_observed.add(key);witness_delays.append(abs(value))
        else:ordinary_delays.append(abs(value))
        delays.append(abs(value))
        for field in ('expected_seconds', 'observed_seconds', 'grid_output_seconds'):
            if field in point:
                clock = float(point[field])
                if not math.isfinite(clock):
                    raise ValueError('Nonfinite native acoustic clock')
                clocks.append(abs(clock))
    if maximum is not None:
        maximum = float(maximum)
        if maximum < 0 or not math.isfinite(maximum):
            raise ValueError('Invalid native acoustic maximum')
        if delays:
            # Do not let a stale declared maximum hide an actual late view.
            maximum = max(maximum, max(delays))
    elif delays:
        maximum = max(delays)

    missing_count = 0
    minimum_shortfall = 0
    source_roles = {}
    for role, source in warp.get('source_kick_alignment', {}).items():
        contract = source.get('native_mixture_reference') or {}
        bass = required_bass_views(source)
        required = {(role, b, 'initial_front') for b in contract.get('initial_front_required_beats', [])}
        required.update((role, b, 'primary') for b in contract.get('canonical_primary_required_beats', []))
        required.update((role, b, 'bass_body') for b in bass['mixture'])
        required.update((role, b, 'estimated_bass') for b in bass['estimate'])
        witnesses=source.get('native_estimate_witnesses')or {}
        required.update((role,b,'native_estimate_mixture') for b in witnesses.get('required_mixture_beats',[]))
        required.update((role,b,'native_estimate_estimated')for b in witnesses.get('required_estimated_beats',[]))
        missing = required - observed
        role_observed = {k for k in observed-witness_observed if k[0] == role and k[2] != 'pcm_initial_front'}
        # Match the unchanged stock native gate: at least eight measured
        # views when the source has eight established events. The later pair
        # gate independently requires the original distinct/coincident beats.
        minimum = 8 if len(source.get('events') or []) >= 8 else 0
        shortfall = max(0, minimum - len(role_observed))
        missing_count += len(missing)
        minimum_shortfall += shortfall
        key_sort = lambda item: (str(item[0]), int(item[1]), str(item[2]))
        source_roles[role] = {
            'required_views': [list(k) for k in sorted(required, key=key_sort)],
            'missing_required_views': [list(k) for k in sorted(missing, key=key_sort)],
            'recognized_distinct_beats': len({k[1] for k in role_observed}),
            'recognized_views': len(role_observed),
            'recognized_independent_body_witnesses':len({k for k in witness_observed if k[0]==role}),
            'minimum_views': minimum, 'minimum_view_shortfall': shortfall,
        }
    coverage_complete = missing_count == 0 and minimum_shortfall == 0
    timing_passed = maximum is not None and not _timing_limit_exceeded(
        maximum, tolerance_seconds, reference_seconds=max(clocks))
    witness_max=max(witness_delays,default=None);ordinary_max=max(ordinary_delays,default=None)
    independent_body_timing_conflict=(witness_max is not None and ordinary_max is not None
        and _timing_limit_exceeded(witness_max,tolerance_seconds,reference_seconds=max(clocks))
        and not _timing_limit_exceeded(ordinary_max,tolerance_seconds,reference_seconds=max(clocks)))
    return {
        'coverage_complete': coverage_complete,
        'missing_mandatory_views_count': missing_count,
        'minimum_view_shortfall': minimum_shortfall,
        'recognized_views_count': len(observed),
        'maximum_measured_drift_seconds': maximum,
        'maximum_ordinary_drift_seconds':ordinary_max,'maximum_independent_body_drift_seconds':witness_max,
        'independent_body_timing_conflict_only':bool(independent_body_timing_conflict),
        'timing_passed': timing_passed,
        'native_candidate_eligible': coverage_complete and timing_passed,
        'roles': source_roles,
        'timing_tolerance_seconds': tolerance_seconds,
    }


def native_candidate_rank(state):
    """Mandatory identity first; same complete-coverage path keeps max-error ranking."""
    maximum = state['maximum_measured_drift_seconds']
    if maximum is None:
        return None
    return (not state['coverage_complete'], state['missing_mandatory_views_count'],
            state['minimum_view_shortfall'], maximum)


def backend_map_signature(warp):
    """The exact numeric controls consumed by the backend, not path metadata."""
    return (warp['output_frames'], tuple((a['source_frame'], a['output_frame']) for a in warp['anchors']))


def native_search_action(current, best=None, *, coverage_backtracked=False):
    """Bound the next action without pretending missing identity is timing error."""
    if current['native_candidate_eligible']:
        return 'accept_for_final_native_reaudit'
    lost_complete = (not current['coverage_complete'] and best is not None
                     and best['coverage_complete'] and not best['timing_passed'])
    if lost_complete and not coverage_backtracked:
        return 'restore_complete_coverage_once_and_damp'
    if lost_complete or current['maximum_measured_drift_seconds'] is None:
        return 'stop_unresolved_native_identity'
    if current.get('independent_body_timing_conflict_only'):
        return 'stop_independent_body_timing_conflict_not_primary_delay'
    if current['timing_passed'] and not current['coverage_complete']:
        return 'stop_missing_identity_not_timing'
    return 'correct_measured_backend_delay'
