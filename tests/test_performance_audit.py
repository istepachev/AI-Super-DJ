import json
import pytest
from superdj.performance_audit import audit, failure_kind


def test_audit_does_not_add_cumulative_snapshots_or_parent_timers(tmp_path):
    for revision,elapsed,cumulative in [(1,10,10),(2,20,30)]:
        (tmp_path/f'session_performance_{revision}.json').write_text(json.dumps({
            'elapsed_seconds':elapsed,'cumulative_metrics':{'seconds':{'render_wall':cumulative,'clip':cumulative/2}}}))
    (tmp_path/'prediction.json').write_text('{"duration_seconds":60}')
    result=audit(tmp_path)
    assert result['attempt_elapsed_seconds']==30
    assert result['latest_cumulative_seconds']['render_wall']==30
    assert result['recorded_attempt_time_to_audio_ratio']==.5
    assert audit(tmp_path,first_revision=2)['attempt_elapsed_seconds']==20
    assert not result['verified_delivery_present']


@pytest.mark.parametrize('data,kind',[
    ({'evidence':{'stage':'source-only timing preflight'}},'native_source_map'),
    ({'evidence':{'final_attack':{'measured':[1]}}},'rendered_deck'),
    ({'error':'insufficient local rhythm coverage'},'recognition_coverage'),
    ({'error':'rendered attacks differ by 3.37 ms'},'paired_decks')])
def test_native_grid_backend_drift_and_missing_coverage_are_separate(data,kind):
    assert failure_kind(data)==kind
