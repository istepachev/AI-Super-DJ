"""Bounded alternative-window search; explicit montage constraints stay fixed."""
from copy import deepcopy
from pathlib import Path
import math

from .render import RenderError
from .transition_quality import TransitionFailure


def unsupported_attack_events(evidence,role):
    """Retain physical source positions across every required timing view."""
    source_timing=evidence.get('source_timing_evidence',{})
    timing=source_timing.get('short_term_timing_continuity',{})
    rate_positions=list(timing.get('worst_source_seconds',[])) if evidence.get('failed_role')==role and not timing.get('passed',True) else []
    # A source-only contradiction can refuse before the warp report exists.
    # Retain its exact original physical coordinate, not the next window's
    # relative beat label. Unverified candidates never become exclusions.
    source_positions=[]
    if evidence.get('failed_role')==role:
        for row in source_timing.get('native_contradictions',[]):
            point=(row.get('tested_visibility') or {}).get('original_source_seconds')
            if isinstance(point,(int,float)) and not isinstance(point,bool) and math.isfinite(point):source_positions.append(float(point))
        candidate=source_timing.get('source_seconds',source_timing.get('candidate_source_seconds'))
        if isinstance(candidate,(int,float)) and not isinstance(candidate,bool) and math.isfinite(candidate):
            for name in ('native_mixture_reference','native_estimated_percussion_reference','original_mixture_reference',
                         'original_estimated_percussion_reference','prepared_original_reference'):
                view=source_timing.get(name) or {}
                delay=view.get('delay_seconds')
                if ((view.get('recognized') is True or view.get('native_unique') is True)
                        and isinstance(delay,(int,float)) and math.isfinite(delay) and abs(delay)>.003):
                    source_positions.append(float(candidate));break
    if role in evidence.get('canonical_attack_rejections',{}):
        return list(dict.fromkeys([*evidence['canonical_attack_rejections'][role],*rate_positions]))
    source=evidence.get('warp',{}).get('source_kick_alignment',{}).get(role,{})
    all_points=[p for p in evidence.get('final_attack',{}).get('measured',[]) if p['role']==role]
    points=[p for p in all_points if not p.get('witness_only')]
    witnesses=[p for p in all_points if p.get('witness_only')]
    from .source_observability import required_bass_views
    required=required_bass_views(source)
    observed={p['beat'] for p in points if p.get('view')=='bass_body'}
    independent={p['beat'] for p in points if p.get('view')=='estimated_bass'}
    failed=(required['mixture']-observed)|(required['estimate']-independent)
    initial=set(source.get('native_mixture_reference',{}).get('initial_front_required_beats',[]))
    initial_observed={p['beat'] for p in points if p.get('view')=='initial_front'}
    failed.update(initial-initial_observed)
    primary=set(source.get('native_mixture_reference',{}).get('canonical_primary_required_beats',[]))
    primary_observed={p['beat'] for p in points if p.get('view')=='primary'}
    failed.update(primary-primary_observed)
    failed.update(p['beat'] for p in points if abs(p.get('delay_seconds',0.))>.003)
    estimate=source.get('native_estimate_witnesses') or {}
    missed_estimate=set(estimate.get('required_mixture_beats',[]))-{p['beat'] for p in witnesses if p.get('view')=='native_estimate_mixture'}
    missed_estimate.update(set(estimate.get('required_estimated_beats',[]))-{p['beat'] for p in witnesses if p.get('view')=='native_estimate_estimated'})
    missed_estimate.update(p['beat'] for p in witnesses if abs(p.get('delay_seconds',0.))>.003)
    return list(dict.fromkeys([*[p['source_seconds'] for p in source.get('events',[]) if p['beat'] in failed],
        *[p['source_seconds'] for p in estimate.get('events',[]) if p['beat'] in missed_estimate],*source_positions,*rate_positions]))


def alternative(plan, records, failure, excluded, attempt, *, sample_rate, ffmpeg):
    from .compact import arrange_sync
    sections = plan.get('sections') or {}
    by_id = {row['id']: row for row in records}
    pair = (failure.outgoing, failure.incoming)
    edge = next((item for item in plan['edges'] if (item['from'],item['to'])==pair), None)
    if edge is None or not sections:
        raise RenderError('No automatic source windows are available for recovery')
    failed_track=failure.evidence.get('failed_track')
    failed_roles=set(failure.evidence.get('failed_roles') or [])
    if failed_track in plan['order'][1:-1] and {'head','tail'}<=failed_roles:
        # Holding the other refused end cannot repair an interior source core.
        # Reuse the existing preserving rebuild search within the same outer
        # attempt budget; it retains other sources, locks and actual audio QA.
        from .source_search import fresh_arrangement_alternative
        return fresh_arrangement_alternative(plan,records,failure,excluded,attempt,
            sample_rate=sample_rate,ffmpeg=ffmpeg)
    options = [(failure.incoming, 'start', 'locked_start'), (failure.outgoing, 'end', 'locked_end')]
    source_role=failure.evidence.get('failed_role') if failure.evidence.get('stage')=='source-only timing preflight' else None
    if source_role=='head':
        options=options[:1]
    elif source_role=='tail':
        options=options[1:]
    elif attempt%2 == 0:
        options.reverse()
    failed_track=failure.evidence.get('failed_track')
    failed_roles=failure.evidence.get('failed_roles') or ([source_role] if source_role else [])
    if failed_track and failed_roles:
        options=[item for item in options if item[0]==failed_track
                 and ('head' if item[1]=='start' else 'tail') in failed_roles]
    for identity, boundary, lock in options:
        section = sections[identity]
        if section.get(lock, True):
            continue
        proposal = deepcopy(plan)
        proposal.pop('sections', None)
        proposal.pop('rhythm_profiles', None)
        # A retry must not select the same unverified mandatory source event
        # under a different relative beat number in a nearly identical window.
        evidence=failure.evidence
        role='head' if boundary=='start' else 'tail'
        if identity==failed_track and role in failed_roles:
            rejected=unsupported_attack_events(evidence,role)
            if rejected:
                prior=proposal.setdefault('rejected_attack_window_events',{}).setdefault(identity,{}).setdefault(role,[])
                prior.extend(t for t in rejected if t not in prior)
        boundaries=proposal.setdefault('rejected_recovery_boundaries',{}).setdefault(identity,{})
        prior_boundaries=boundaries.setdefault(role,[])
        if section[boundary] not in prior_boundaries:prior_boundaries.append(section[boundary])
        for item in proposal['edges']:
            if boundary=='start' and item['to']==identity:
                item.setdefault('cue_locks', {}).pop('incoming_start_seconds', None)
            if boundary=='end' and item['from']==identity:
                item.setdefault('cue_locks', {}).pop('outgoing_end_seconds', None)
        previous = (section['start'],section['end'])
        blocked = deepcopy(excluded)
        blocked.setdefault(identity, []).append(previous)
        radius = 16*4*60/float(by_id[identity]['bpm'])
        bars = list(by_id[identity]['downbeats'])
        index = min(range(len(bars)),key=lambda i:abs(bars[i]-section[boundary]))
        choices = [bars[index+offset] for offset in (-16,-8,8,16) if 0<=index+offset<len(bars)]
        choices += [float(c.get('time',c.get('seconds',-1))) for c in by_id[identity].get('cue_candidates',[])
                    if c.get('reviewed') or float(c.get('confidence') or 0)>=.5]
        choices=[t for t in choices if all(abs(t-prior)>=1/sample_rate for prior in prior_boundaries)]
        # Native opener/ending boundaries have no edge cue lock. Holding only
        # edge locks allowed the solver to move the other end and retry the
        # same failed overlap while reporting that its boundary had changed.
        ranges={key:{b:[s[b],s[b]] for b in ('start','end')} for key,s in sections.items()}
        ranges[identity].update({boundary:[max(0.,section[boundary]-radius),section[boundary]+radius],
                                 boundary+'_choices':choices})
        preferences = proposal.get('mixing_preferences') or {}
        try:
            candidate = arrange_sync(proposal, records, sample_rate=sample_rate,
                zhilin=plan.get('style')=='zhilin', ffmpeg=ffmpeg,
                target_play_seconds=preferences.get('target_play_seconds',210.),
                maximum_play_seconds=preferences.get('maximum_play_seconds',300.),
                allow_long_play=bool(plan.get('long_play_explicit')),
                prefer_native_fronts=bool(plan.get('prefer_native_fronts')),
                excluded_sections=blocked, section_ranges=ranges)
        except RenderError:
            continue
        if candidate['order'] != plan['order']:
            raise RuntimeError('Window recovery changed the approved order')
        if abs(candidate['sections'][identity][boundary]-section[boundary])<1/sample_rate:
            raise RuntimeError('Window recovery retained the failed source boundary')
        # Holding other automatic endpoints during this one trial must not turn
        # them into user locks in the next trial or a future revision.
        for key, value in candidate['sections'].items():
            for flag in ('locked_start','locked_end'):
                value[flag] = sections[key].get(flag,False)
        from .chapter_duration import retain_chapter_target
        candidate,duration_recovery=retain_chapter_target(candidate,records,identity,
            'head' if boundary=='start' else 'tail',sample_rate=sample_rate,ffmpeg=ffmpeg)
        excluded.setdefault(identity, []).append(previous)
        return candidate, {'changed_track':identity,'boundary':boundary,'previous_section':list(previous),
            'new_section':[candidate['sections'][identity]['start'],candidate['sections'][identity]['end']],
            'order_preserved':True,'overlap_lengths_preserved':True,'chapter_duration_recovery':duration_recovery}
    if failed_track and failed_roles:
        # A refused event near the end of a 32-bar overlap may remain inside
        # every window in the local 16-bar radius. Use the existing preserving
        # native search in this same attempt, before declaring the source
        # infeasible. This changes no outer/index budget or audio gate.
        from .source_search import fresh_arrangement_alternative
        return fresh_arrangement_alternative(plan,records,failure,excluded,attempt,
            sample_rate=sample_rate,ffmpeg=ffmpeg)
    raise RenderError('No alternative window satisfies the same overlap, source, playback and lock constraints')


def _short_profile_candidate(records, failure):
    """One supported transient profile after default R2 output was refused."""
    evidence=failure.evidence
    warp=evidence.get('warp',{})
    identity=evidence.get('failed_track')
    if evidence.get('stage')=='source-only timing preflight' or warp.get('rubberband_engine')!='r2':return None
    if warp.get('rubberband_options')!=['--fast','--detector-perc']:return None
    row=next((r for r in records if r['id']==identity),None)
    if row is None or any(row.get(k)is not None for k in ('rubberband_engine_override','rubberband_profile_override')):return None
    updated=deepcopy(records)
    selected=next(r for r in updated if r['id']==identity)
    selected['rubberband_profile_override']='short'
    return updated,{'changed_track':identity,'boundary':'backend_profile','engine':'r2','profile':'short',
        'source_windows_clock_and_overlap_unchanged':True,'explicit_source_profile_preserved':True,
        'timing_or_pitch_threshold_changed':False}


def widen_sparse_rolling_pair(plan, records, failure, *, sample_rate, ffmpeg):
    """Try more shared beats when the shorter blend lacks corroboration."""
    from .compact import CompactRouteRefusal, arrange_sync

    if failure.evidence.get('stage') != 'paired deck attack coverage':
        return None
    pair = failure.outgoing, failure.incoming
    candidate = deepcopy(plan)
    outgoing, incoming = ((candidate.get('sections') or {}).get(key, {}) for key in pair)
    if outgoing.get('locked_end', True) or incoming.get('locked_start', True):
        return None
    edge = next((edge for edge in candidate['edges'] if (edge['from'], edge['to']) == pair), None)
    if edge is None or edge.get('automatic_overlap_width') is not True or edge.get('overlap_bars') != 8:
        return None
    edge.pop('cue_locks', None)
    edge['overlap_bars'] = 16
    preferences = candidate.get('mixing_preferences', {})
    options = {k: preferences[k] for k in ('target_play_seconds', 'maximum_play_seconds', 'allow_long_play')
               if k in preferences}
    sections = plan['sections']
    adjustable = {(pair[0], 'end'), (pair[1], 'start')}
    ranges = {identity: {boundary: [section[boundary], section[boundary]]
                         for boundary in ('start', 'end')
                         if boundary in section and (identity, boundary) not in adjustable}
              for identity, section in sections.items()}
    try:
        candidate = arrange_sync(candidate, records, sample_rate=sample_rate, ffmpeg=ffmpeg,
                                 zhilin=candidate.get('style') == 'zhilin', prefer_native_fronts=True,
                                 section_ranges=ranges, **options)
    except CompactRouteRefusal:
        return None
    for identity, section in candidate['sections'].items():
        if section.get('predicted_chapter_seconds', 60) < 60 - 1e-6:
            return None
        # Planner-internal cue locks hold the same location during the search.
        # Only user locks can bypass calibration of those automatic endpoints.
        for boundary in ('start', 'end'):
            flag = 'locked_' + boundary
            section[flag] = sections[identity].get(flag, False)
    return candidate, {'changed_edge': pair, 'boundary': 'overlap_width',
                       'previous_bars': 8, 'selected_bars': 16, 'timing_or_pitch_threshold_changed': False}


def render_with_recovery(plan, records, prepared, output, work, *, renderer=None, maximum_attempts=3, **controls):
    from .rolling_prefix import local_retries
    with local_retries(controls.get('rolling_storage')):
        return _render_attempts(plan, records, prepared, output, work, renderer, maximum_attempts, controls)


def _render_attempts(plan, records, prepared, output, work, renderer, maximum_attempts, controls):
    from .render import render_plan,SourceWindowError
    from .storage import write_json
    renderer = renderer or render_plan
    original = deepcopy(plan)
    candidate = deepcopy(plan)
    excluded, history = {}, []
    from .execution import current
    indexed=maximum_attempts==3 and current() is not None and hasattr(current(),'render_index')
    # Rolling jobs without a render index also admit each join independently.
    # Two early CUE adjustments must not exhaust the first trial at a later join.
    per_pair = maximum_attempts == 3 and (indexed or controls.get('rolling_storage'))
    limit = 1 + len(records) + 2 * max(0, len(records) - 1) if per_pair else maximum_attempts
    window_counts={};working_records=records
    reanchored = set()
    widened = set()
    work = Path(work)
    for attempt in range(limit):
        directory = work if attempt==0 else work/f'alternative-{attempt}'
        try:
            rendered = renderer(candidate, working_records, prepared, output, directory, **controls)
        except (TransitionFailure,SourceWindowError) as error:
            if isinstance(error,SourceWindowError):
                # The stock clip wrapper normally supplies this directed
                # context. Preserve the same native finite search for a
                # direct/cache replay source-boundary refusal as well.
                order=candidate['order'];identity=error.identity
                if identity not in order or len(order)<2:raise
                position=order.index(identity)
                edge=candidate['edges'][position if error.roles==['tail'] and position<len(order)-1 else max(0,position-1)]
                error=TransitionFailure(edge['from'],edge['to'],str(error),
                    {'failed_track':identity,'failed_roles':error.roles,**error.evidence})
            history.append({'attempt':attempt+1,'from':error.outgoing,'to':error.incoming,
                'reason':str(error),'evidence':error.evidence})
            write_json(work/'window_recovery.json', {'status':'searching','attempts':history})
            if controls.get('rolling_storage'):
                from .rolling_premix import retire_refused_decks
                retire_refused_decks(directory)
            if attempt+1>=limit:
                write_json(work/'window_recovery.json', {'status':'failed','attempts':history})
                error.failed_candidate_plan=deepcopy(candidate)
                error.failed_candidate_records=deepcopy(working_records)
                raise error
            try:
                from .native_clock_reanchor import reanchor_verified_clock

                fix = reanchor_verified_clock(working_records, candidate, error) if indexed else None
                if fix:
                    track = fix[1]['changed_track']
                    role = error.evidence.get('failed_role')
                    if (track, role) in reanchored:
                        fix = None
                    else:
                        reanchored.add((track, role))
                profile=fix or (_short_profile_candidate(working_records,error) if indexed else None)
                grow = None
                pair = error.outgoing, error.incoming
                if profile is None and controls.get('rolling_storage') and pair not in widened:
                    widened.add(pair)
                    grow = widen_sparse_rolling_pair(candidate, working_records, error,
                                                     sample_rate=controls.get('sample_rate', 44100),
                                                     ffmpeg=controls.get('ffmpeg'))
                if profile is not None:
                    working_records,selection=profile
                elif grow is not None:
                    candidate, selection = grow
                else:
                    hashes={r['id']:r.get('provenance',{}).get('source_sha256') or r.get('path') for r in working_records}
                    key=(error.outgoing,error.incoming,hashes.get(error.outgoing),hashes.get(error.incoming))
                    used=window_counts.get(key,0)
                    if per_pair and used >= maximum_attempts - 1:
                        raise RenderError('Local source-window alternatives exhausted')
                    candidate, selection = alternative(candidate, working_records, error, excluded,
                        used + 1 if per_pair else attempt + 1,
                        sample_rate=controls.get('sample_rate',44100), ffmpeg=controls.get('ffmpeg'))
                    window_counts[key]=used+1
            except RenderError:
                write_json(work/'window_recovery.json', {'status':'failed','attempts':history})
                error.failed_candidate_plan=deepcopy(candidate)
                error.failed_candidate_records=deepcopy(working_records)
                raise error
            history[-1]['selection'] = selection
            # Retain exact next native proposal before it executes. A later
            # complete-set pacing or service failure must not lose the last
            # selected geometry/profile or pretend that it was accepted.
            write_json(work/'window_recovery.json', {'status':'searching','attempts':history})
            continue
        except RenderError as error:
            from .playtime_policy import PlaytimeRefusal
            if isinstance(error.__cause__,PlaytimeRefusal):
                error.failed_candidate_plan=deepcopy(candidate)
                error.failed_candidate_records=deepcopy(working_records)
                write_json(work/'window_recovery.json',{'status':'pacing_refused','attempts':history})
            raise
        if candidate['order'] != original['order']:
            raise RuntimeError('Recovery changed track order')
        rendered['window_recovery'] = {'attempts':history,'alternatives_used':len(history),
            'constraints_relaxed':False,'maximum_attempts':limit,
            'maximum_window_alternatives_per_pair':maximum_attempts-1 if per_pair else None,
            'shared_render_index_budget_retained':indexed}
        return rendered, candidate
    raise RuntimeError('Unreachable recovery state')
