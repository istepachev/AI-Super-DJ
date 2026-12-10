"""A structural impossibility certificate must be an optimistic upper bound."""

from copy import deepcopy

import pytest

from superdj import compact, planner
from superdj.programme import ProgrammeRequest
from superdj.programme_capacity import assess_capacity
from test_new_workflow import record


def measured(identity, duration, bpm=120, *, weak=False):
    row = record(identity, duration, bpm)
    row['provenance'] = {'source_sha256': identity * 64}
    beats = row['beats']
    profile = {'executed': True, 'source_sha256': identity * 64,
               'reference_dbfs': -12., 'threshold_dbfs': -28.,
               'rows': [{'time': t, 'end': e, 'bass_dbfs': -45. if weak else -12.}
                        for t,e in zip(beats, beats[1:]+[duration])]}
    return row, profile


def test_source_bound_never_undercuts_a_stock_plan(monkeypatch):
    data = [measured(k, d, bpm) for k,d,bpm in [('a', 250, 118),('b', 280, 120),('c', 310, 124)]]
    rows = [r for r,p in data]
    profiles = {r['id']:p for r,p in data}
    monkeypatch.setattr(compact, 'bass_profile', lambda row, **kw:profiles[row['id']])
    plan = planner.plan_tracks(rows, mode='fixed')
    plan['mixing_preferences'] = {'duration_budget_basis':'chapter interval'}
    arranged = compact.arrange_sync(plan, rows, zhilin=True)
    upper = assess_capacity(rows, profiles, ProgrammeRequest(650, max_exceptions=1), pool_complete=True)
    by_id = {r.identity:r for r in upper.source_bounds}
    for i, key in enumerate(arranged['order']):
        value = arranged['sections'][key]['predicted_chapter_seconds']
        role = 'first_seconds' if i == 0 else 'last_seconds' if i == len(rows)-1 else 'middle_seconds'
        assert value <= getattr(by_id[key], role)+1e-8
    seconds = sum(s['predicted_chapter_seconds'] for s in arranged['sections'].values())
    assert upper.maximum_seconds >= seconds
    assert upper.maximum_normal_slots == 3


def test_certified_short_sources_cannot_all_use_incoming_stretch_without_outgoing_cost():
    request = ProgrammeRequest(720, max_exceptions=4)
    bounds = assess_capacity([], {}, request, remaining_durations=[150.] * 12,
                             remaining_durations_are_upper_bounds=True, pool_complete=True)
    # One final source can optimistically stretch above three minutes. The
    # eleven interior/first sources have obligatory outgoing overlap, unlike
    # the final one; they cannot all be counted as ordinary chapters.
    assert bounds.proved_shortage
    assert bounds.maximum_normal_slots == 1
    assert bounds.maximum_track_count == 1
    assert all(r.middle_seconds < 180 for r in bounds.source_bounds)
    assert bounds.maximum_seconds < bounds.requested_minimum_seconds


def test_unknown_duration_and_malformed_analysis_expand_capacity():
    request = ProgrammeRequest(720, max_exceptions=4)
    row, profile = measured('a', 160)
    row['beats'] = list(reversed(row['beats']))
    result = assess_capacity([row], {'a':profile}, request,
                             remaining_durations=[None, 135., float('nan')], pool_complete=True)
    assert not result.proved_shortage
    assert result.maximum_normal_slots == 4
    assert all(r.middle_seconds >= 300. for r in result.source_bounds)


def test_unbound_bass_profile_cannot_exclude_a_record():
    row, profile = measured('a', 300, weak=True)
    request = ProgrammeRequest(720, max_exceptions=4)
    valid = assess_capacity([row], {'a':profile}, request, pool_complete=True)
    wrong = deepcopy(profile)
    wrong['source_sha256'] = 'mismatched'
    unbound = assess_capacity([row], {'a':wrong}, request, pool_complete=True)
    assert valid.source_bounds[0].middle_seconds == 0.
    assert unbound.source_bounds[0].middle_seconds > 180.
    assert unbound.source_bounds[0].evidence == 'stock_grid_only_optimistic_bass'


def test_proof_requires_complete_eligible_pool_and_stock_geometry():
    request = ProgrammeRequest(720, max_exceptions=4)
    assert not assess_capacity([], {}, request).applicable
    assert not assess_capacity([], {}, request, pool_complete=True, custom_geometry=True).applicable
    assert not assess_capacity([], {}, request, pool_complete=True, long_play=True).applicable
    assert not assess_capacity([], {}, request, pool_complete=True, automatic=False).applicable
    malformed = {**request.as_dict(), 'chapter_range_seconds':123}
    assert not assess_capacity([], {}, malformed, pool_complete=True).applicable
    assert not assess_capacity([], {}, request, pool_complete=True, expected_pool_size=1).applicable
    discovered = {**request.as_dict(), 'source_probes':[{'path':'admitted.flac'}]}
    assert not assess_capacity([], {}, discovered, pool_complete=True).applicable


def test_fixed_endpoints_and_requested_count_are_respected():
    request = ProgrammeRequest(720, count=4, max_exceptions=0)
    remaining = {'a':{'upper_seconds':300.}, 'b':{'upper_seconds':300.},
                 'c':{'upper_seconds':300.}, 'd':{'upper_seconds':150.}}
    free = assess_capacity([], {}, request, remaining_durations=remaining, pool_complete=True)
    locked = assess_capacity([], {}, request, remaining_durations=remaining, pool_complete=True, first_id='d')
    assert free.maximum_track_count == 4
    assert not free.proved_shortage
    assert locked.maximum_track_count == 3 and locked.proved_shortage
    assert not assess_capacity([], {}, request, pool_complete=True, first_id='unknown').applicable
