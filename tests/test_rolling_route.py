from types import SimpleNamespace

from superdj.compact import CompactRouteRefusal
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
