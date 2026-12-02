from types import SimpleNamespace
from contextlib import contextmanager

import pytest

from superdj import kick_grid, sync
from tools.transition_pipeline_v2.fresh_precise_timing import activate_exact_timing, AttackProjectionMemo


class Objects:
    def __init__(self):self.engines={}
    def engine_for(self,stage):return self.engines.setdefault(stage,'stock-'+stage)


def test_fresh_namespace_and_correct_memo_order():
    session=SimpleNamespace(objects=Objects());ordinary=kick_grid.template_attack_rows;old_drift=sync.transient_drift
    @contextmanager
    def memo_scope(module):
        assert module.template_attack_rows is not ordinary
        yield
    memo=SimpleNamespace(installed=memo_scope)
    with activate_exact_timing(session,fresh_build=True,signal_memo=memo,measurement_module=kick_grid) as epoch:
        assert len(epoch)==64
        assert sync.transient_drift is not old_drift
        assert all(len(session.objects.engine_for(stage))==64 for stage in ('native_clock','clip','overlap'))
        assert session.objects.engine_for('decode')=='stock-decode'
    assert kick_grid.template_attack_rows is ordinary and sync.transient_drift is old_drift
    assert session.objects.engines=={'decode':'stock-decode'}


def test_never_relabel_existing_receipt_namespace():
    session=SimpleNamespace(objects=Objects())
    with pytest.raises(ValueError):
        with activate_exact_timing(session,fresh_build=False):pass
    session.objects.engine_for('clip')
    with pytest.raises(ValueError):
        with activate_exact_timing(session,fresh_build=True):pass
    assert session.objects.engines=={'clip':'stock-clip'}


def test_geometry_reused_when_only_method_changes():
    warp={'anchors':[{'source_frame':0,'output_frame':0},{'source_frame':48000,'output_frame':50000}],
          'trim_start_seconds':0.,'source_kick_alignment':{'head':{'events':[{'beat':1,'source_seconds':.5,'output_seconds':25000/48000}]}}}
    memo=AttackProjectionMemo(capacity=2)
    initial=memo.get(warp,48000,source_identity='a');warp['mix_method']='echo';repeat=memo.get(warp,48000,source_identity='a')
    assert initial==repeat and memo.hits==1 and memo.misses==1 and not repeat['hard_veto']
    changed=memo.get(warp,48000,source_identity='b');assert changed==initial and memo.misses==2
