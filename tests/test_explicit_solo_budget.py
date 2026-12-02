"""Explicit user solo targets must not count either neighbouring overlap."""
import pytest
from superdj.compact import arrange_sync
from superdj.planner import plan_tracks
from test_new_workflow import record


def plan(rows):
 p=plan_tracks(rows,mode='fixed')
 p['mixing_preferences']={'duration_budget_basis':'solo excluding overlaps','target_solo_seconds':210.,'minimum_solo_seconds':60.}
 return p


def test_solo_target_reduces_automatic_overlaps_before_shortening_supported_solo():
 rows=[record(i,480)for i in 'abc'];p=plan(rows)
 result=arrange_sync(p,rows,zhilin=True)
 assert result['order']==['a','b','c']
 assert all(180<=s['predicted_solo_seconds']<=240 for s in result['sections'].values())
 assert all(s['predicted_play_seconds']<=300 for s in result['sections'].values())
 assert any(e['overlap_bars']<32 for e in result['edges'])
 assert all(s['minimum_solo_seconds']==60 and s['duration_budget_basis']=='solo excluding overlaps'for s in result['sections'].values())


def test_required_short_source_keeps_60_seconds_solo_without_repeat():
 rows=[record('a',420),record('b',121),record('c',420)]
 result=arrange_sync(plan(rows),rows,zhilin=True)
 assert result['order']==['a','b','c']
 section=result['sections']['b']
 assert 60<=section['predicted_solo_seconds']<180
 assert section['predicted_play_seconds']<=121.1
 assert not any(s.get('minimum_repeat')for s in result['sections'].values())


def test_stored_solo_contract_survives_another_arrangement_call():
 rows=[record(i,480)for i in 'abc'];first=arrange_sync(plan(rows),rows,zhilin=True)
 second=arrange_sync(first,rows,zhilin=True)
 assert all(180<=s['predicted_solo_seconds']<=240 for s in second['sections'].values())
 assert all(s['target_solo_seconds']==210 for s in second['sections'].values())


@pytest.mark.parametrize('bad',[float('nan'),-1,301])
def test_invalid_solo_floor_cannot_disable_duration_guard(bad):
 rows=[record('a',420)];p=plan(rows);p['mixing_preferences']['minimum_solo_seconds']=bad
 with pytest.raises(ValueError,match='Minimum solo'):
  arrange_sync(p,rows)
