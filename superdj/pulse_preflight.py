"""Evidence available before the first pitch-preserving stretch.

Only necessary conditions of existing final checks can refuse a window.
A guide, a future transient, or an inferred grid point is never an attack.
"""
from __future__ import annotations

from math import ceil, isfinite
from numbers import Integral

from .source_observability import required_bass_views
from .timing_safety import SourceWindowFailure


def paired_floor(beats):
    """Even the sparse paired route needs eight distinct hits on each deck."""
    return min(8, beats - 1)


def coverage_floor(total):
    """The global deck test starts at 32 observed or unknown positions."""
    return 0 if total < 32 else max(8, ceil(total / 4))


def window_requirement(audible):
    """Minimum observed attacks in one audible local window."""
    return max(2, ceil(audible / 4))


def local_passed(audible, recognized, longest, windows):
    """Unchanged local acceptance criteria for this exact audible route."""
    return (all(w['passed'] for w in windows) and longest <= 8
            and (audible == 0 or recognized > 0))


def local_counts(count, active, known):
    """Use exactly the same sliding windows on predicted and final observations."""
    unknown = active - known
    longest = run = 0
    for i in range(1, count):
        run = run + 1 if i in unknown else 0
        longest = max(longest, run)
    width = min(16, count)
    windows = []
    for start in sorted({*range(0, count - width + 1, 4), count - width}):
        audible = active.intersection(range(start, start + width))
        if len(audible) < 4:
            continue
        required = window_requirement(len(audible))
        matched = len(audible & known)
        windows.append(dict(start_beat=start, end_beat=start + width,
                            audible_beats=len(audible), recognized_beats=matched,
                            required_recognized_beats=required, passed=matched >= required))
    return longest, windows


def _index(beat):
    if isinstance(beat, bool) or not isinstance(beat, Integral):
        raise ValueError('Expected an integer source beat index')
    return int(beat)


def role_forecast(source, beats, *, tolerance=.003):
    """Predict coverage, assuming all interior beats are audible for warnings.

    Native offsets are measured against a source clock, NOT output errors.
    No risk flag can disallow audio or replace the late listening checks.
    """
    count = _index(beats)
    if count < 2 or not isfinite(tolerance) or tolerance <= 0:
        raise ValueError('Invalid overlap clock')
    events = source['events']
    hits = {_index(p['beat']) for p in events}
    if len(hits) != len(events):
        raise ValueError('Duplicate native attack indices')
    interior = set(range(1, count))
    if not hits <= interior:
        raise ValueError('Native attack outside the interior beat clock')
    contract = source.get('native_mixture_reference') or {}
    bass = required_bass_views(source)
    required = ({_index(v) for v in contract.get('canonical_primary_required_beats', [])}
                | {_index(v) for v in contract.get('initial_front_required_beats', [])}
                | bass['mixture'] | bass['estimate'])
    longest, windows = local_counts(count, interior, hits)
    weak = [w['start_beat'] for w in windows if not w['passed']]
    offsets = {_index(p['beat']): float(p['offset_seconds']) for p in events
               if p.get('offset_seconds') is not None}
    if not all(isfinite(t) for t in offsets.values()):
        raise ValueError('Non-finite native attack offset')
    jumps = sorted(i for i, t in offsets.items()
                   if i-1 in offsets and abs(t-offsets[i-1]) > 2*tolerance + 1.e-12)
    sections = []
    for section in range(3):
        start, end = 1 + section*(count-1)//3, 1 + (section+1)*(count-1)//3
        sections.append(dict(first=start, end_exclusive=end, observed=len(hits & set(range(start, end)))))
    flags = []
    if longest > 8 or weak:
        flags.append('check_audible_coverage')
    if jumps:
        flags.append('check_local_phase_changes')
    floor = max(coverage_floor(count-1), paired_floor(count))
    missing = sorted(required - hits)
    return dict(beats=count, interior=count-1, source_events=len(hits),
                unknown_beats=sorted(interior - hits), sections=sections,
                minimum_possible_to_pass=floor, missing_required_source_beats=missing,
                insufficient_source_support=len(hits) < floor or bool(missing),
                longest_gap_if_audible=longest, weak_window_starts_if_audible=weak,
                compared_adjacent_offsets=sum(i-1 in offsets for i in offsets),
                adjacent_phase_changes=jumps, warnings=flags)


def template_forecast(source, beats, mapping):
    """The same source-only evidence for advisory and strict render paths."""
    from .pulse_risk import inspection_order
    result = role_forecast(source, beats)
    rank = inspection_order(source, mapping, required_bass_views(source))
    if rank:
        result['inspection_order'] = rank
    return result


def source_warnings(warp):
    """Summarise native templates when the downstream recovery policy is unknown.

    No missing event can veto a generic fallback. A strict renderer can
    separately evaluate before_stretch with its actual preservation policy.
    """
    sources = warp.get('source_kick_alignment') or {}
    hints = {}
    for role, source in sources.items():
        mapping = (warp.get('input_output_beat_mapping') or {}).get(role)
        if (role not in ('tail', 'head') or not source.get('events') or not mapping
                or len(mapping) < 3 or any(p.get('beat', i) != i for i,p in enumerate(mapping))):
            continue
        hints[role] = dict(template_forecast(source, len(mapping)-1, mapping),
                           advisory_only=True, output_measured=False)
    return hints

def isolated_forecast(source, warp, role, beats, sample_rate):
    """Upper bound for the fallback used only when no deck role has templates.

    Each recognized output peak must lie within 3 ms of BOTH its immutable
    mapped source peak and its shared clock. A disjoint pair of intervals
    cannot contribute a usable observation, even with perfect stretching.
    """
    from .attack_preflight import frame_range
    from .pulse_isolated import isolated_source_targets

    available, disjoint, points = [], [], []
    for i, point, frame, target in isolated_source_targets(source, warp, role, sample_rate):
        if target is None:
            continue
        expected = float(target / sample_rate)
        grid = float(point['output_seconds'])
        # Even two intersecting continuous ranges can miss every integer frame.
        if frame_range(target, grid, sample_rate, warp['output_frames']) is None:
            disjoint.append(dict(beat=i, source_frame=frame, mapped_seconds=expected,
                                 grid_seconds=grid, offset_seconds=expected-grid))
        else:
            available.append(dict(beat=i, offset_seconds=expected-grid))
            points.append((i, float(target), grid))
    report = role_forecast(dict(events=available), beats)
    report.update(branch='isolated_peaks', isolated_count=len(available)+len(disjoint),
                  disjoint_native_grid_targets=disjoint, output_measured=False,
                  projection=dict(rate=sample_rate, frames=warp['output_frames'], points=points))
    return report


def before_stretch(warp, shared_beats, *, allow_native_attack_preservation,
                   source_path=None, sample_rate=None):
    """Reject only a proven impossibility under a frozen source contract.

    The generic transient fallback can measure points outside these templates.
    It must not inherit a ceiling from a path it will never run.
    """
    sources = warp.get('source_kick_alignment', {})
    if not shared_beats or allow_native_attack_preservation:
        return {}
    if warp.get('source_attack_controls_unapplied'):
        # Same failure as the original post-stretch guard, before writing audio.
        roles = [role for role in shared_beats if role in sources]
        raise SourceWindowFailure(
            'source rhythm needs another compatible window; local attack replacement is disabled',
            role=roles[0] if len(roles) == 1 else None,
            evidence=dict(reason='source_attack_controls_unapplied', affected_roles=roles))
    templates = any(source.get('events') for source in sources.values())
    if not templates:
        if (source_path is None or sample_rate is None or not warp.get('anchors')
                or warp.get('timing_audit_pcm_start_frame')):
            return {}
        import soundfile as sf
    result = {}
    for role, beats in shared_beats.items():
        mapping = warp.get('input_output_beat_mapping', {}).get(role)
        if not mapping or len(mapping) != beats + 1:
            continue
        if any(point.get('beat', i) != i for i, point in enumerate(mapping)):
            continue
        if templates:
            if role not in sources:
                continue
            report = template_forecast(sources[role], beats, mapping)
        else:
            with sf.SoundFile(source_path) as source:
                report = isolated_forecast(source, warp, role, beats, sample_rate)
        result[role] = report
        if report['insufficient_source_support']:
            raise SourceWindowFailure(
                'no adequate shared acoustic attack evidence even with perfect stretching; '
                'choose another compatible window', role=role, evidence=report)
    return result


def before_incoming(previous, transition, incoming, *, tolerance=.003):
    """Can this exact frozen A and even a perfect future B pass paired SYNC?

    Only for sequential renders. An unrendered B cannot provide any measured
    primary beat outside its frozen native observation set. Missing
    evidence must defer to the normal paired check.
    """
    from .integrity import _timing_limit_exceeded
    from .transition_quality import TransitionFailure

    if transition.get('tempo_technique') != 'shared_phase_sync' or not incoming:
        return
    if previous['id'] != transition['from'] or incoming['beats'] != transition['beats']:
        raise ValueError('Inconsistent clock or previous deck in paired preflight')
    audit = (previous.get('warp') or {}).get('post_render_transient_audit', {}).get('final')
    if not audit or 'measured' not in audit:
        return
    points = [p for p in audit['measured'] if p['role']=='tail' and not p.get('witness_only')]
    beats = transition['beats']
    first = {p['beat'] for p in points}
    possible = set(range(1,beats))-set(incoming['unknown_beats'])
    if incoming.get('branch') == 'isolated_peaks':
        from .attack_preflight import paired_capacity
        paired_capacity(previous, transition, incoming, tolerance=tolerance)
    common = first & possible
    if len(common) >= paired_floor(beats):
        return
    largest = max((abs(p['observed_seconds']-p['grid_output_seconds']) for p in points),
                  default=0.)
    scale = max([1.] + [abs(p[k]) for p in points for k in ('observed_seconds','grid_output_seconds')])
    if (common and min(len(first),len(possible))>=8
            and not _timing_limit_exceeded(largest,tolerance/2,reference_seconds=scale)):
        return
    raise TransitionFailure(transition['from'],transition['to'],
        'no adequate shared acoustic attack evidence even with a perfect incoming stretch',
        {'stage':'paired coverage before incoming stretch', 'incoming_stretch_not_started':True,
         'maximum_possible_common_beats':sorted(common),'outgoing_measured_beats':sorted(first),
         'incoming_possible_beats':sorted(possible),'outgoing_maximum_seconds':largest,
         'timing_gate_relaxed':False,'combined_wave_checked':False})


def before_next_track(previous, transition, *, tolerance=.003):
    """Stop only if the immutable outgoing deck alone makes SYNC impossible.

    The sequential renderer has not opened the incoming deck yet. No
    prediction, routing-dependent audibility or hypothetical incoming
    attack is allowed to reject an option at this stage.
    """
    from .integrity import _timing_limit_exceeded
    from .kick_grid import measured_attack_side
    from .transition_quality import TransitionFailure, reliability

    if transition.get('tempo_technique') != 'shared_phase_sync':
        return
    if previous['id'] != transition['from']:
        raise ValueError('Inconsistent outgoing deck before incoming preparation')
    audit = (previous.get('warp') or {}).get('post_render_transient_audit', {}).get('final')
    if not audit or 'measured' not in audit:
        return
    if not isfinite(tolerance) or tolerance <= 0 or _index(transition['beats']) < 2:
        raise ValueError('Invalid overlap clock')
    floor = paired_floor(transition['beats'])
    evidence = dict(stage='outgoing deck before incoming preparation',
                    incoming_preparation_not_started=True, incoming_stretch_not_started=True,
                    timing_gate_relaxed=False, combined_wave_checked=False,
                    failed_track=previous['id'], failed_roles=['tail'], passed=False,
                    minimum_paired_support=floor, tolerance_seconds=tolerance)

    def refusal(reason):
        return TransitionFailure(transition['from'], transition['to'], reason, evidence)

    try:
        side, _, scale, witnesses = measured_attack_side(previous, 'tail', tolerance)
    except ValueError as error:
        raise refusal(str(error)) from error
    coverage = reliability([previous], transition)
    largest = max(map(abs, side.values()), default=None)
    evidence.update(outgoing_measured_beats=sorted(side), outgoing_maximum_seconds=largest,
                    independent_native_body_witnesses=witnesses, reliability=coverage)
    if len(side) < floor:
        raise refusal('no adequate shared acoustic attack evidence even with a perfect incoming stretch')
    if _timing_limit_exceeded(largest, tolerance, reference_seconds=scale):
        evidence['offending_beats'] = sorted(
            i for i, dt in side.items()
            if _timing_limit_exceeded(abs(dt), tolerance, reference_seconds=scale))
        raise refusal(f'an individual rendered attack misses the shared clock by {largest*1000:.3f} ms')
    if not coverage['passed']:
        raise refusal('insufficient recognized rhythm coverage on the outgoing deck')
