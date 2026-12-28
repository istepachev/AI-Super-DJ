"""Source-only SYNC with CUE chapter targets and a separate full-deck cap."""
from __future__ import annotations

from copy import deepcopy
from bisect import bisect_left, bisect_right
from itertools import product
import numpy as np

from .render import RenderError, _Window, _grid, _beat_window, _local_window_evidence, _local_validation_possible
from .sync import shared_clock
from .zhilin_late import from_structure
from .rhythm import BassWindows, bass_profile


class CompactRouteRefusal(RenderError):
    """Finite source/geometry refusal with the affected route context."""

    def __init__(self, message, source_ids, *, pair=None, unsupported_auto_sources=()):
        super().__init__(message)
        self.source_ids = tuple(source_ids)
        self.pair = tuple(pair) if pair is not None else None
        self.unsupported_auto_sources = tuple(unsupported_auto_sources)


def _front_support(cumulative, first, last):
    """Rank observed source windows. Only the rendered PCM can pass the mix gate."""
    count = int(cumulative[last] - cumulative[first])
    interior = int(last-first)
    hits = np.flatnonzero(np.diff(cumulative[first:last+1]))
    longest = int(np.diff(np.r_[-1, hits, interior]).max()-1)
    # Interior only: neither boundary is an independent attack witness.
    width = min(15, interior)
    local = cumulative[first+width:last+1:4] - cumulative[first:last-width+1:4]
    weakest = int(min(local.min(), cumulative[last]-cumulative[last-width]))
    return dict(native_primary_count=count, native_interior_count=interior,
                native_longest_gap=longest, native_weakest_local_count=weakest)


def _window_risk(evidence):
    if 'native_primary_count' not in evidence:
        return 0.
    count = evidence['native_primary_count']
    interior = evidence['native_interior_count']
    # Prefer contiguous evidence even with a high aggregate hit count.
    local = max(0, 4-evidence['native_weakest_local_count'])/4
    gap = max(0, evidence['native_longest_gap']-8)/8
    # A directly observed early/late front is stronger contrary evidence
    # than a gap. Prefer a different legal section before decoding the pair.
    # This never rejects a locked section or changes the measured source.
    disputed = evidence.get('native_disputed_count', 0)
    return max(0., 1-count/max(8., .65*interior), local, gap) + min(3, disputed)


def arrange_sync(plan, records, *, target_solo_seconds=None, maximum_solo_seconds=None,
                 target_play_seconds=210., maximum_play_seconds=300.,
                 minimum_play_seconds=60., sample_rate=48000, zhilin=False, ffmpeg=None,
                 allow_long_play=False, excluded_sections=None, section_ranges=None,
                 prefer_native_fronts=False):
    """Choose energetic cores and stable overlap windows without project timings.

    Factory plans target CUE chapters; explicit legacy plans retain full-deck
    targets. Full playback includes both adjacent overlaps. Solo excludes them. Short sources
    retain as much usable content as possible. Insufficient evidence/source
    length is recorded, never hidden by silence, repetition or a hard cut.
    Explicit locks/overlap lengths remain mandatory.
    """
    if (not np.isfinite(target_play_seconds) or not np.isfinite(maximum_play_seconds)
            or target_play_seconds < 180 or maximum_play_seconds < target_play_seconds
            or (not allow_long_play and (target_play_seconds > 240 or maximum_play_seconds > 300))):
        raise ValueError("Full playback target must be 180–240 seconds; maximum at most 300")
    preferences = plan.get('mixing_preferences') or {}
    chapter_budget = preferences.get('duration_budget_basis') == 'chapter interval'
    solo_budget = preferences.get('duration_budget_basis') == 'solo excluding overlaps'
    minimum_solo_seconds = float(preferences.get('minimum_solo_seconds', 60.)) if solo_budget else 8.
    if solo_budget:
        target_solo_seconds = float(preferences.get('target_solo_seconds', 210.))
    if not np.isfinite(minimum_solo_seconds) or not 8 <= minimum_solo_seconds <= maximum_play_seconds:
        raise ValueError('Minimum solo time must be finite and fit the full playback cap')
    play_low,play_high=(max(120.,target_play_seconds-30),target_play_seconds+30) if allow_long_play else (180.,240.)
    if maximum_solo_seconds is None:maximum_solo_seconds=maximum_play_seconds
    if target_solo_seconds is not None and not 180 <= target_solo_seconds <= 240:
        raise ValueError("Legacy solo target must be 180–240 seconds; full playback cap still applies")
    if not 8 <= maximum_solo_seconds <= maximum_play_seconds:
        raise ValueError("Solo maximum must fit within the full playback maximum")
    if not np.isfinite(minimum_play_seconds) or minimum_play_seconds < 60 or minimum_play_seconds > target_play_seconds:
        raise ValueError("Minimum selected playback must be 60 seconds or longer")
    result = deepcopy(plan)
    if prefer_native_fronts:
        result['prefer_native_fronts'] = True
    by_id = {str(row['id']): row for row in records}
    order = result['order']
    if set(order) != set(by_id) or len(set(order)) != len(order):
        raise ValueError("SYNC selection must retain every unique input")
    windows = {}
    native_fronts = {}
    if prefer_native_fronts:
        from .native_onset_grid import confirmed_record

        for row in records:
            source = confirmed_record(row)
            if source:
                times = np.asarray(source['corrected_beats_seconds'])
                from .native_onset_grid import CLOCK_TOLERANCE_SECONDS
                support = [bool(item['source_primary_observed'] and
                                abs(item.get('raw_front_offset_seconds', 0.) or 0.) <= CLOCK_TOLERANCE_SECONDS)
                           for item in source['observations']]
                disputed = [bool(item['source_primary_observed'] and not ok)
                            for item, ok in zip(source['observations'], support)]
                native_fronts[row['id']] = times, np.r_[0, np.cumsum(support)], np.r_[0, np.cumsum(disputed)]

    def candidates(identity, count, native=False):
        key = identity, count, native
        if key in windows:
            return windows[key]
        row = by_id[identity]
        from .execution import current,cached
        session=current()
        if session is not None and getattr(session,'render_index',None) is not None:
            import hashlib,json
            from pathlib import Path
            try:metadata=hashlib.sha256(json.dumps(row,sort_keys=True,allow_nan=False,default=lambda x:x.tolist()).encode()).hexdigest()
            except (ValueError,TypeError,AttributeError):metadata=None
            if metadata is not None:
                def produce():return _source_windows(row,count,native,sample_rate)
                value=cached('sync_windows',{'metadata_sha256':metadata,'bars':count,'native':native,
                    'prefer_native_fronts': prefer_native_fronts,
                    'sample_rate':sample_rate,'algorithm_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},produce,session.work)
                windows[key]=value
                return value
        windows[key]=_source_windows(row,count,native,sample_rate)
        return windows[key]

    def _source_windows(row,count,native,sample_rate):
        grid = _grid(row, .75)
        if not grid[0] and not _local_validation_possible(row, grid):
            raise CompactRouteRefusal(f"{row['id']}: compact SYNC requires a usable grid: {grid[1]}", (row['id'],))
        choices = []
        beat_count = round(count * 4)
        indices = range(len(grid[2]) - beat_count) if native else range(len(grid[3]) - count)
        for i in indices:
            try:
                window = (_Window(grid[2][i:i + beat_count + 1].copy(), count, 4, row['bpm'],
                                  round(beat_count * 60 / row['bpm'] * sample_rate)) if native else
                          _beat_window(grid[2], grid[3], i, count, row['bpm'], sample_rate, grid[4]))
                if np.max(np.abs(np.diff(window.times) / (60 / row['bpm']) - 1)) > .15:
                    continue
                evidence = _local_window_evidence(row, grid[2], window)
                if not grid[0] and (not evidence['strong_local_neural_evidence'] or evidence['local_timing_confidence'] < .75):
                    continue
                witness = native_fronts.get(row['id'])
                if witness is not None:
                    times, cumulative, disputed = witness
                    first = np.searchsorted(times, window.times[0]+1/sample_rate)
                    last = np.searchsorted(times, window.times[-1]-1/sample_rate)
                    evidence.update(_front_support(cumulative, first, last))
                    evidence['native_disputed_count'] = int(disputed[last] - disputed[first])
                choices.append((float(window.times[0]), float(window.times[-1]), i, evidence))
            except RenderError:
                continue
        return choices

    unusable_grids = {}

    def automatic_candidates(identity, count):
        # A stock geometry refusal is evidence about this source's window
        # search only. Invalid arrays and unrelated service errors propagate.
        try:
            return candidates(identity, count)
        except CompactRouteRefusal as error:
            unusable_grids[identity] = str(error)
            windows[(identity,count,False)] = []
            return []

    automatic_bars = (32, 16, 8)
    counts = []
    explicit = []
    natives = []
    for edge in result['edges']:
        if edge.get('transition_policy', 'sync') != 'sync':
            raise ValueError('An explicit different technique needs a reviewed raw/preserving plan; it cannot be overwritten by compact SYNC')
        native_beats = edge.get('overlap_beats')
        if native_beats is not None:
            if isinstance(native_beats, bool) or not isinstance(native_beats, int) or not 8 <= native_beats <= 256 or edge.get('overlap_bars') is not None or len(edge.get('cue_locks', {})) != 2:
                raise ValueError("Native beat exception needs 8–256 beats, both locks and no overlap_bars")
        a, b = by_id[edge['from']], by_id[edge['to']]
        change = max(abs(a['bpm'] / b['bpm'] - 1), abs(b['bpm'] / a['bpm'] - 1))
        if 'overlap_bars' in edge:
            supplied = edge['overlap_bars']
            if isinstance(supplied, bool) or not isinstance(supplied, int) or supplied not in {2, 4, 8, 16, 32, 40, 44}:
                raise ValueError('Invalid explicit overlap_bars')
        requested = native_beats / 4 if native_beats else edge.get('overlap_bars')
        preferred = requested or (16 if change > .20 else 32)
        available = [preferred] if requested else [n for n in automatic_bars if n <= preferred]
        if requested:
            chosen = next((n for n in available if candidates(a['id'], n, native_beats is not None) and candidates(b['id'], n, native_beats is not None)), None)
        else:
            chosen = next((n for n in available if automatic_candidates(a['id'], n) and automatic_candidates(b['id'], n)), None)
        if chosen is None:
            pair = (a['id'], b['id'])
            # Only zero supported windows independently across *every* stock
            # automatic overlap proves a source cannot be placed on any other
            # auto edge. A pair alone, or a requested overlap, cannot do so.
            unsupported = tuple(identity for identity in pair if not requested and
                                not any(automatic_candidates(identity,n) for n in automatic_bars))
            reason = next((unusable_grids[key] for key in unsupported if key in unusable_grids),
                          f"{a['id']} → {b['id']}: no supported common SYNC window")
            raise CompactRouteRefusal(reason, unsupported or pair, pair=pair, unsupported_auto_sources=unsupported)
        counts.append(chosen)
        explicit.append(requested is not None)
        natives.append(native_beats is not None)

    # Bass measurement matters only when both sides support a stock window.
    # Structural failures should not decode/measure an entire discarded plan.
    profiles = {identity: bass_profile(by_id[identity], ffmpeg=ffmpeg) for identity in order}
    bass = {identity: BassWindows(profile) for identity, profile in profiles.items()}

    from .playtime_policy import playback_intent
    intents={identity:playback_intent(by_id[identity]) if chapter_budget else None for identity in order}
    def duration_settings(position):
        intent=intents[order[position]]
        if intent and intent['kind']=='brief':return 120.,90.,150.
        if intent and intent['kind']=='highlight':return 285.,270.,300.
        return target_play_seconds,play_low,play_high

    # Resolve the music once per source. Never move a lock, or remove any
    # candidates from the timing, native-front and bass safety checks.
    late = {i: from_structure(by_id[i]) for i in order
            if zhilin and not allow_long_play and not intents[i]}
    selection_cache = {}
    def choose_section(position):
        cache_key = (position, counts[position - 1] if position else 0,
                     counts[position] if position < len(counts) else 0)
        if cache_key in selection_cache:
            return selection_cache[cache_key]
        identity = order[position]
        row = by_id[identity]
        desired,low,high=duration_settings(position)
        phrase = late.get(identity)
        intent=intents[identity]
        duration = float(row.get('duration', row.get('duration_seconds')))
        previous = result['edges'][position - 1] if position else {}
        following = result['edges'][position] if position < len(counts) else {}
        start_lock = (previous.get('cue_locks') or {}).get('incoming_start_seconds')
        end_lock = (following.get('cue_locks') or {}).get('outgoing_end_seconds')
        endpoints = [float(t) for t in row['downbeats']]
        heads = candidates(identity, counts[position - 1], natives[position - 1]) if position else [(t, t, 0, {}) for t in [0.] + endpoints]
        tails = candidates(identity, counts[position], natives[position]) if position < len(counts) else [(t, t, 0, {}) for t in endpoints + [duration]]
        # These independent bounds previously ran only inside every head/tail
        # Cartesian pair. Apply the identical predicate before bass screening.
        limits=(section_ranges or{}).get(identity,{})
        def allowed(boundary,value):
            low,high=limits.get(boundary,(-float('inf'),float('inf')))
            return low<=value<=high and any(abs(value-c)<=1/sample_rate for c in limits.get(boundary+'_choices',[value]))
        heads=[w for w in heads if allowed('start',w[0])]
        tails=[w for w in tails if allowed('end',w[1])]
        rejected=(result.get('rejected_attack_window_events') or {}).get(identity,{})
        heads=[w for w in heads if not any(w[0]<=t<=w[1] for t in rejected.get('head',[]))]
        tails=[w for w in tails if not any(w[0]<=t<=w[1] for t in rejected.get('tail',[]))]
        if start_lock is not None:
            heads = [w for w in heads if abs(w[0] - start_lock) < 1 / sample_rate]
        elif position:
            heads = [w for w in heads if bass[identity].support(w[0] + .40 * (w[1] - w[0]), w[1]) >= .80
                     and bass[identity].support(w[0] + .48 * (w[1] - w[0]), w[0] + .70 * (w[1] - w[0])) >= .80
                     and bass[identity].weak_gap(w[0] + .48 * (w[1] - w[0]), w[0] + .70 * (w[1] - w[0])) <= .80]
        if end_lock is not None:
            tails = [w for w in tails if abs(w[1] - end_lock) < 1 / sample_rate]
        elif position < len(counts):
            tails = [w for w in tails if bass[identity].support(w[0], w[0] + .65 * (w[1] - w[0])) >= .80
                     and bass[identity].support(w[0] + .40 * (w[1] - w[0]), w[0] + .60 * (w[1] - w[0])) >= .80
                     and bass[identity].weak_gap(w[0] + .40 * (w[1] - w[0]), w[0] + .60 * (w[1] - w[0])) <= .80]
        structure = row.get('structure', [])
        ts = np.array([s['time'] for s in structure])
        energy = np.array([s['energy'] for s in structure])
        activity = np.array([s.get('vocal_activity', s.get('tonal_activity_proxy', 0)) for s in structure])
        cumulative = np.r_[0., np.cumsum(energy)]
        activity_sum = np.r_[0., np.cumsum(activity)]

        def mean_between(values, first, last):
            left, right = np.searchsorted(ts, [first, last])
            return float((values[right] - values[left]) / max(1, right - left))

        cue_scores = {round(c['time'], 4): float(c.get('confidence', 0)) + .5 * float(c.get('novelty', 0))
                      for c in row.get('cue_candidates', [])}
        in_duration = shared_clock(by_id[order[position - 1]]['bpm'], row['bpm'], round(counts[position - 1] * 4), sample_rate)['duration_seconds'] if position else 0.
        out_duration = shared_clock(row['bpm'], by_id[order[position + 1]]['bpm'], round(counts[position] * 4), sample_rate)['duration_seconds'] if position < len(counts) else 0.
        full_cap=(300.+out_duration if intent and intent['kind']=='highlight' else maximum_play_seconds)
        protected = row.get('protected_ranges', [])
        # The late-head bass gap is independent of every possible tail.
        # Cache once per head to avoid repeatedly scanning the same profile
        # in the Cartesian source-window search.
        posthandoff_gaps = ({(w[0], w[1]): bass[identity].weak_gap(
                             w[0] + .55 * (w[1] - w[0]), w[1]) for w in heads}
                           if position and start_lock is None else {})
        # All pair scores use the same structure measurements. Map the source
        # times to structure indices once, then retain the original arithmetic.
        window_times = sorted({t for w in heads + tails for t in w[:2]})
        structure_indices = dict(zip(window_times, np.searchsorted(ts, window_times)))
        def core_energy(first, last):
            left, right = structure_indices[first], structure_indices[last]
            return float((cumulative[right] - cumulative[left]) / max(1, right-left))

        head_terms = {tuple(w[:2]): (mean_between(activity_sum, *w[:2]), cue_scores.get(round(w[0], 4), 0))
                      for w in heads}
        tail_terms = {tuple(w[:2]): (mean_between(activity_sum, *w[:2]), cue_scores.get(round(w[1], 4), 0))
                      for w in tails}
        def missing_fronts(window):
            evidence = window[3]
            return _window_risk(evidence)

        head_penalty = {tuple(w[:2]): missing_fronts(w) for w in heads}
        tail_penalty = {tuple(w[:2]): missing_fronts(w) for w in tails}
        # Only the tails inside the original duration constraints can qualify.
        # Keep the original iteration order and perform the full checks below.
        tail_starts = [w[0] for w in tails]
        sorted_tails = all(a <= b for a, b in zip(tail_starts, tail_starts[1:]))
        maximum_body = min(maximum_solo_seconds + 1e-6, full_cap + 1e-6 - in_duration - out_duration)
        rejected_sections = (excluded_sections or {}).get(identity, [])
        if solo_budget:
            rank = lambda c: (not low <= c[3] <= high, max(0., low-c[3], c[3]-high), c[0], c[1])
        elif chapter_budget:
            rank = lambda c: (not low <= c[7] <= high, max(0., low-c[7], c[7]-high), c[0], c[1])
        else:
            rank = lambda c: (c[0], c[1])
        best, best_rank = None, None
        for head in heads:
            eligible = tails
            if sorted_tails:
                # The margin avoids discarding floating-point boundary cases.
                first = bisect_left(tail_starts, head[1] + minimum_solo_seconds - 1e-8)
                last = bisect_right(tail_starts, head[1] + maximum_body + 1e-8)
                eligible = tails[first:last]
            for tail in eligible:
                start, core_start, core_end, end = head[0], head[1], tail[0], tail[1]
                if any(abs(start-a)<1/sample_rate and abs(end-b)<1/sample_rate
                       for a,b in rejected_sections):
                    continue
                solo = core_end - core_start
                if solo < minimum_solo_seconds or solo > maximum_solo_seconds + 1e-6:
                    continue
                if any(start > float(r[0]) or end < float(r[1]) for r in protected):
                    continue
                played = solo + in_duration + out_duration
                if played > full_cap + 1e-6:
                    continue
                # Prioritise minimum total playback, then the full-deck target. A
                # short radio edit is not extended artificially to hit a goal.
                budgeted = played - out_duration if chapter_budget else played
                target_distance = abs(budgeted - desired)
                if target_solo_seconds is not None:
                    target_distance = abs(solo - target_solo_seconds)
                score = target_distance / 30 + 20 * max(0, minimum_play_seconds - budgeted)
                scored_duration = solo if solo_budget else budgeted
                score += 5 * max(0, low-scored_duration, scored_duration-high) / 30
                score -= 4 * core_energy(core_start, core_end)
                score -= .5 * (head_terms[(start, core_start)][1] + tail_terms[(core_end, end)][1])
                score += .7 * (head_terms[(start, core_start)][0] + tail_terms[(core_end, end)][0])
                if prefer_native_fronts:
                    score += 6 * (head_penalty[(start, core_start)] + tail_penalty[(core_end, end)])
                # After bass has transferred, a late intro break is no longer
                # covered by the old deck. Prefer windows that avoid a sustained
                # hole there; brief native fills remain permissible.
                if position and start_lock is None:
                    gap = posthandoff_gaps[(start, core_start)]
                    score += 5 * max(0., gap - .8)
                # Avoid selecting only an intro when an energetic central core
                # scores equally. This is not a claim of a known Cue ordinal.
                score += .15 * abs((core_start + core_end) / 2 - duration / 2) / max(duration, 1)
                if phrase is not None:
                    score += float(phrase.cost(core_start, core_end, duration))
                if identity in late and chapter_budget:
                    score += .15 * max(0., 120. - solo) + .020 * max(0., 180. - solo)
                    if duration <= 210.:
                        score += .15 * (start + duration - end)
                choice = (score, start, end, solo, played, head, tail, budgeted)
                choice_rank = rank(choice)
                if prefer_native_fronts:
                    # Rhythm evidence distinguishes two otherwise legal windows.
                    # A sparse observation is a preference, never a proof of failure.
                    chapter = played - out_duration
                    few_fronts = sum(window[3].get('native_primary_count', 8) < 8
                                     for window in (head, tail))
                    weak_windows = sum(penalty > 0 for penalty in
                        (head_penalty[(start, core_start)], tail_penalty[(core_end, end)]))
                    outside = chapter_budget and not low <= chapter <= high
                    choice_rank = (chapter < minimum_play_seconds - 1e-6, few_fronts, outside,
                                   weak_windows, *choice_rank)
                if best is None or choice_rank < best_rank:
                    best, best_rank = choice, choice_rank
        selection_cache[cache_key] = best
        return selection_cache[cache_key]

    # A source can support each overlap separately but not both and a useful
    # body. Prefer long transitions, but reduce them if doing so recovers the
    # minimum playback or the full playback target, including both overlaps.
    def deficiency(position, selection):
        if selection is None:
            return 10000.
        if solo_budget:
            _,low,high=duration_settings(position)
            return 20*max(0., minimum_solo_seconds-selection[3])+max(0., low-selection[3], selection[3]-high)
        missing = max(0, minimum_play_seconds - selection[7]) * 20
        identity = order[position]
        if identity in late and chapter_budget:
            missing += 10. * max(0., 120. - selection[3])
            phrase = late[identity]
            if phrase is not None and not phrase.covered(selection[5][1], selection[6][0]):
                missing += 2.
        duration = float(by_id[order[position]].get('duration', by_id[order[position]].get('duration_seconds')))
        if chapter_budget and position < len(counts):
            edge = result['edges'][position]
            out = shared_clock(by_id[edge['from']]['bpm'], by_id[edge['to']]['bpm'],
                               round(counts[position]*4), sample_rate)['duration_seconds']
            duration = max(0., duration-out)
        _,low,high=duration_settings(position)
        play_floor = min(low, duration)
        missing += max(0, play_floor - selection[7])
        missing += max(0, selection[7]-high)
        if prefer_native_fronts and chapter_budget:
            # Search the existing shorter, legal automatic widths if they
            # remove a local hole. Explicit widths and boundaries stay fixed.
            missing += sum(_window_risk(window[3]) for window in selection[5:7])
        return missing

    for _ in range(len(counts) * 3 + 1):
        selections = [choose_section(i) for i in range(len(order))]
        failures = [i for i, section in enumerate(selections) if deficiency(i, section) > 0]
        if not failures:
            break
        trials = []
        for position in failures:
            for edge_index in (position - 1, position):
                if 0 <= edge_index < len(counts) and not explicit[edge_index] and counts[edge_index] > 8:
                    old = counts[edge_index]
                    counts[edge_index] = 32 if old == 40 else 16 if old == 32 else 8
                    new_selections = [choose_section(i) for i in (edge_index, edge_index + 1)]
                    improvement = sum(deficiency(i, selections[i]) - deficiency(i, s)
                                      for i, s in zip((edge_index, edge_index + 1), new_selections))
                    trials.append((improvement, edge_index, counts[edge_index]))
                    counts[edge_index] = old
        if not trials or max(trials)[0] <= 0:
            # Two adjacent overlaps can need a coordinated reduction before
            # either one admits a source section. A zero-improvement single
            # step is not evidence that the whole compact problem is infeasible.
            joint_trials = []
            for position in failures:
                adjacent = [j for j in (position-1, position)
                            if 0 <= j < len(counts) and not explicit[j] and counts[j] > 8]
                if len(adjacent) != 2:
                    continue
                levels = [[n for n in (32,16,8) if n <= counts[j]] for j in adjacent]
                before = [counts[j] for j in adjacent]
                affected = sorted({i for j in adjacent for i in (j,j+1)})
                for proposed in product(*levels):
                    if list(proposed) == before:
                        continue
                    for j,n in zip(adjacent,proposed):counts[j]=n
                    improvement = sum(deficiency(i,selections[i])-deficiency(i,choose_section(i))
                                      for i in affected)
                    joint_trials.append((improvement, sum(proposed), tuple(adjacent), proposed))
                for j,n in zip(adjacent,before):counts[j]=n
            if joint_trials and max(joint_trials)[0] > 0:
                _,_,indices,proposed = max(joint_trials)
                for j,n in zip(indices,proposed):counts[j]=n
                continue
            if any(s is None for s in selections):
                missing = [order[i] for i,s in enumerate(selections) if s is None]
                raise CompactRouteRefusal(f"{', '.join(missing)}: locks/source/grid leave no compact section within the {maximum_play_seconds:g}s full playback maximum; review cues/grid instead of extending the track", missing)
            break  # Keep the best evidence-supported short-source exception.
        _, edge_index, count = max(trials)
        counts[edge_index] = count
    else:
        raise RenderError("Compact duration selection did not converge")

    sections, warnings = {}, []
    for position, (identity, selected) in enumerate(zip(order, selections)):
        _, start, end, solo, played, head, tail, budgeted = selected
        desired,low,high=duration_settings(position)
        intent=intents[identity]
        full_cap=300.+played-budgeted if intent and intent['kind']=='highlight' else maximum_play_seconds
        sections[identity] = {'start': start, 'end': end, 'source_span_seconds': end - start,
            'predicted_solo_seconds': solo, 'predicted_play_seconds': played,
            'target_solo_seconds': target_solo_seconds if solo_budget else max(8., desired-(budgeted-solo)), 'maximum_solo_seconds': maximum_solo_seconds,
            'minimum_solo_seconds': minimum_solo_seconds,
            'target_play_seconds': desired, 'maximum_play_seconds': full_cap,
            'target_play_range_seconds': [low,high], 'allow_long_play': bool(allow_long_play or intent and intent['kind']=='highlight'),
            'playback_intent': intent,
            'duration_budget_basis': 'solo excluding overlaps' if solo_budget else 'chapter interval' if chapter_budget else 'full deck including incoming and outgoing overlaps',
            'predicted_chapter_seconds': budgeted if chapter_budget else played-(shared_clock(by_id[identity]['bpm'], by_id[order[position+1]]['bpm'], round(counts[position]*4), sample_rate)['duration_seconds'] if position<len(counts) else 0.),
            'minimum_play_seconds': minimum_play_seconds,
            'selection': 'energetic source core; CUE-DETR/structure candidates and valid beat/bar windows; no project timing',
            'head_local_evidence': head[3], 'tail_local_evidence': tail[3],
            'incoming_posthandoff_weak_bass_maximum_seconds': bass[identity].weak_gap(start + .55 * (head[1] - start), head[1]) if position else 0.,
            'locked_start': (result['edges'][position - 1].get('cue_locks') or {}).get('incoming_start_seconds') is not None if position else False,
            'locked_end': (result['edges'][position].get('cue_locks') or {}).get('outgoing_end_seconds') is not None if position < len(result['edges']) else False,
            'duration_exception': not play_low <= budgeted <= play_high,
            'chapter_duration_exception_reason': (f"selected {intent['kind']}: {intent['reason']}" if intent else 'native source cannot cover a three-minute chapter and its outgoing overlap'
                if chapter_budget and budgeted<play_low and float(by_id[identity].get('duration',by_id[identity].get('duration_seconds')))<play_low+(played-budgeted)
                else 'no evidence-supported chapter in the target range under source, grid, locks and full-deck cap'
                if chapter_budget and not play_low<=budgeted<=play_high else None)}
        if identity in late:
            phrase = late[identity]
            sections[identity]['late_phrase'] = None if phrase is None else {
                'peak_seconds': phrase.peak, 'retreat_seconds': phrase.retreat,
                'peak_in_solo': bool(head[1] <= phrase.peak <= tail[0]),
                'clean_start_seconds': head[1], 'transition_start_seconds': tail[0]}
            if chapter_budget and solo < 120.:
                warnings.append(f'{identity}: short source, grid or fixed transitions leave {solo:.2f}s solo')
        if played < minimum_play_seconds:
            warnings.append(f"{identity}: source and stable grid permit only {played:.2f}s playback before minimum-playback preparation")
        elif not play_low <= budgeted <= play_high:
            warnings.append(f"{identity}: source/grid/locks leave {budgeted:.2f}s {'chapter interval' if chapter_budget else 'full playback'} outside the {play_low:g}–{play_high:g}s target; {solo:.2f}s solo")
    for i, edge in enumerate(result['edges']):
        edge.update(transition_policy='sync')
        if prefer_native_fronts:
            edge.setdefault('automatic_overlap_width', not explicit[i])
        if not natives[i]:
            edge['overlap_bars'] = counts[i]
        edge.setdefault('cue_locks', {}).update(outgoing_end_seconds=sections[edge['from']]['end'],
                                               incoming_start_seconds=sections[edge['to']]['start'])
    result.update(sections=sections, section_warnings=warnings, rhythm_profiles=profiles, style='zhilin' if zhilin else 'default',
        section_policy=f"shared-phase SYNC; target {play_low:g}–{play_high:g}s {'chapter interval' if chapter_budget else 'full playback including both overlaps'}, hard maximum {maximum_play_seconds:g}s; minimum {minimum_play_seconds:g}s; short-play loops are best effort",
        long_play_explicit=bool(allow_long_play))
    return result
