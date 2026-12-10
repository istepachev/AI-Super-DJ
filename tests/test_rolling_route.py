from types import SimpleNamespace

from superdj.compact import CompactRouteRefusal
from superdj.recovery import widen_sparse_rolling_pair
from superdj.rolling_route import render_unused_folder
from superdj.transition_quality import TransitionFailure


def test_rolling_folder_excludes_proven_source_then_only_the_failed_edge(tmp_path):
    seen = []
    records = [{'id': key} for key in ('a', 'b', 'c', 'd')]

    def planning(args, rows, *, route):
        order = tuple(row['id'] for row in rows)
        seen.append((order, route['forbidden_edges']))
        if 'd' in order:
            raise CompactRouteRefusal('no supported stock window', ('d',),
                                      pair=('c', 'd'), unsupported_auto_sources=('d',))
        return {'order': order}

    def rendering(args, rows, plan):
        if not seen[-1][1]:
            raise TransitionFailure('a', 'b', 'rendered blend failed', {})
        return plan

    result = render_unused_folder(SimpleNamespace(work=str(tmp_path)), records,
                                  planner=planning, renderer=rendering)
    assert result == {'order': ('a', 'b', 'c')}
    assert seen == [
        (('a', 'b', 'c', 'd'), []),
        (('a', 'b', 'c'), []),
        (('a', 'b', 'c'), [('a', 'b')]),
    ]


def test_rolling_folder_reorders_short_chapter_before_rendering(tmp_path):
    seen = []

    def planning(args, rows, *, route):
        forbidden = route['forbidden_edges']
        seen.append(forbidden)
        if not forbidden:
            return {'order': ['a', 'b', 'c'], 'sections': {'b': {'predicted_chapter_seconds': 54.59}}}
        return {'order': ['b', 'a', 'c'], 'sections': {'b': {'predicted_chapter_seconds': 61}}}

    records = [{'id': key} for key in ('a', 'b', 'c')]
    result = render_unused_folder(SimpleNamespace(work=str(tmp_path)), records, planner=planning,
                                  renderer=lambda args, rows, selected: selected['order'])
    assert result == ['b', 'a', 'c']
    assert seen == [[], [('b', 'c')]]


def test_sparse_pair_can_gain_common_beats_without_changing_user_locks(monkeypatch):
    observed = []
    def arrange(plan, records, **kwargs):
        observed.append(kwargs['section_ranges'])
        for section in plan['sections'].values():
            section.update(locked_start=True, locked_end=True)
        return plan

    monkeypatch.setattr('superdj.compact.arrange_sync', arrange)
    window = {'from': 'a', 'to': 'b', 'overlap_bars': 8, 'automatic_overlap_width': True,
              'cue_locks': {'outgoing_end_seconds': 180., 'incoming_start_seconds': 0.}}
    following = {'from': 'b', 'to': 'c', 'cue_locks': {'outgoing_end_seconds': 200.}}
    plan = {'sections': {'a': {'start': 0., 'end': 180., 'locked_end': False},
                         'b': {'start': 0., 'end': 200., 'locked_start': False, 'locked_end': True}},
            'edges': [window, following]}
    evidence = TransitionFailure('a', 'b', 'sparse', {'stage': 'paired deck attack coverage'})
    replacement, details = widen_sparse_rolling_pair(plan, [], evidence, sample_rate=48000, ffmpeg=None)
    assert replacement['edges'][0]['overlap_bars'] == 16
    assert replacement['edges'][1] == following and plan['edges'][0] == window
    assert observed == [{'a': {'start': [0., 0.]}, 'b': {'end': [200., 200.]}}]
    assert replacement['sections']['a']['locked_start'] is False
    assert replacement['sections']['b']['locked_end'] is True
    assert not details['timing_or_pitch_threshold_changed']
    manual = dict(plan, edges=[dict(window, automatic_overlap_width=False), following])
    assert widen_sparse_rolling_pair(manual, [], evidence, sample_rate=48000, ffmpeg=None) is None
    plan['sections']['a']['locked_end'] = True
    assert widen_sparse_rolling_pair(plan, [], evidence, sample_rate=48000, ffmpeg=None) is None
    assert len(observed) == 1
