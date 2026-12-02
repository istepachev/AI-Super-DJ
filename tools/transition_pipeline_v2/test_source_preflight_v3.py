"""Fast in-memory regression tests. No production PCM or folders written."""
from copy import deepcopy
from io import BytesIO
from pathlib import Path
import hashlib
import sys

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0,str(Path(__file__).parent))
from source_preflight_v3 import (CoverageBits, role_coverage_failures, fixed_rate_prefix,
    final_observation_prefix, isolated_role_projection, SourcePreflightIndex, CueAdviceIndex,
    ClockReceiptIndex, SourceControlsFailureMemo, missing_native_meter, _key, verify_stock)
from superdj.timing_safety import initialize_rate_reference,audit_warp_rates
from superdj.kick_grid import validate_overlap_attacks


def test_pins():verify_stock()


def test_fixed_rate_prefix_cannot_override_recovery_and_detects_stock_failure():
    a=[{'source_frame':i*24000,'output_frame':i*24000}for i in range(10)]
    w={'anchors':a,'input_output_beat_mapping':{}};initialize_rate_reference(w,48000)
    w['anchors'][3]['source_frame']+=700
    official=audit_warp_rates(deepcopy(w),48000,stage='unit',enforce=False)
    assert official['passed'] is False
    assert fixed_rate_prefix(w,48000,immutable_map=False)['state']=='UNKNOWN'
    result=fixed_rate_prefix(w,48000,immutable_map=True)
    assert result['criterion']=='stock_bar_rate_span' and result['hard_veto']
    assert result['processed_nodes']<18
    w['anchors'][3]['source_frame']-=700
    assert audit_warp_rates(deepcopy(w),48000,stage='unit',enforce=False)['passed']
    assert fixed_rate_prefix(w,48000,immutable_map=True)['state']=='UNKNOWN'


def test_prefix_coverage_unknown_pending_and_definite_lack():
    r={'universe_beats':list(range(1,32)), 'possible_beats':list(range(1,10)), 'complete':True}
    i=CoverageBits.from_role(r)
    assert len(i.possible_prefix([1,2], [1,2,3]))==8
    assert len(i.possible_prefix([1,2],[1,2,3,4]))==7
    assert i.possible_prefix([1],[2,3]) is None
    assert i.minimum(32)==(8,0,8)


def _clip(name,role,n=16,bad=None,required=()):
    rows=[]
    for k in range(1,n):
        t=k*.5;delta=bad[1] if bad and bad[0]==k else 0.
        rows.append(dict(role=role,beat=k,view='primary',observed_seconds=t+delta,grid_output_seconds=t))
    source={'native_mixture_reference':{'initial_front_required_beats':list(required)}}
    return {'id':name,'warp':{'source_kick_alignment':{role:source},'post_render_transient_audit':{'final':{'measured':rows,'unverified':[]}}}}


def test_final_prefix_is_proved_from_frozen_complete_context_only():
    clips=[_clip('A','tail'),_clip('B','head',bad=(3,.004))]
    edge=dict(**{'from':'A','to':'B'},tempo_technique='shared_phase_sync',beats=16)
    witness=dict(identical_complete_detector_context=True,final_pcm_unchanged=True,evidence_sha256='a'*64,maximum_possible_timestamp_seconds=100.)
    assert final_observation_prefix(clips,edge,finalized=[{1,2,3}]*2,possible=[set(range(1,16))]*2,PCM_context={})['state']=='UNKNOWN'
    assert final_observation_prefix(clips,edge,finalized=[{1,2}]*2,possible=[set(range(1,16))]*2,PCM_context=witness)['state']=='UNKNOWN'
    result=final_observation_prefix(clips,edge,finalized=[{1,2,3}]*2,possible=[set(range(1,16))]*2,PCM_context=witness)
    assert result['criterion']=='finalized_individual_clock_error'
    with pytest.raises(ValueError):validate_overlap_attacks(clips,[deepcopy(edge)])
    # Individually allowable clocks but intolerable paired difference.
    clips=[_clip('A','tail',bad=(4,.002)),_clip('B','head',bad=(4,-.002))]
    assert final_observation_prefix(clips,edge,finalized=[set(range(1,5))]*2,possible=[set(range(1,16))]*2,PCM_context=witness)['criterion']=='finalized_paired_clock_error'
    with pytest.raises(ValueError):validate_overlap_attacks(clips,[deepcopy(edge)])
    clips=[_clip('A','tail'),_clip('B','head')]
    assert final_observation_prefix(clips,edge,finalized=[set(range(1,16))]*2,possible=[set(range(1,16))]*2,PCM_context=witness)['state']=='UNKNOWN'
    assert validate_overlap_attacks(clips,[deepcopy(edge)])


def test_mandatory_view_prefix_rejection_is_not_missing_future_view():
    clips=[_clip('A','tail',required=[4]),_clip('B','head')];edge={'from':'A','to':'B','beats':16,'tempo_technique':'shared_phase_sync'}
    witness=dict(identical_complete_detector_context=True,final_pcm_unchanged=True,evidence_sha256='2'*64,maximum_possible_timestamp_seconds=300.)
    assert final_observation_prefix(clips,edge,finalized=[{1,2,3}]*2,possible=[set(range(1,16))]*2,PCM_context=witness)['state']=='UNKNOWN'
    result=final_observation_prefix(clips,edge,finalized=[{1,2,3,4}]*2,possible=[set(range(1,16))]*2,PCM_context=witness)
    assert result['criterion']=='finalized_mandatory_view_missing' and result['view']=='initial_front'
    with pytest.raises(ValueError):validate_overlap_attacks(clips,[edge])


def test_projection_recomputes_clock_from_same_native_measurement():
    mapping=[{'beat':i,'source_seconds':i*.5,'output_seconds':i*.5} for i in range(9)]
    get=lambda frame,centre:(frame/48000+.0061,True)
    old=isolated_role_projection(mapping,0.,48000,get)
    assert len(old['disjoint_native_grid_targets'])==7
    faster=[{**p,'output_seconds':p['output_seconds']*.9}for p in mapping]
    new=isolated_role_projection(faster,0.,48000,get)
    assert len(new['shared_grid_compatible_beats'])==7
    assert new['source_peak_positions'][0]['source_seconds']==old['source_peak_positions'][0]['source_seconds']


def test_native_peak_index_reuses_an_observation_but_invalidates_bytes():
    class Stock:
        @staticmethod
        def source_ceiling(warp,rate,path=None):raise AssertionError('Expected exact isolated branch')
        @staticmethod
        def required_role_checks(*a):return []
        @staticmethod
        def pair_ceiling(*a):return {'reject':False}
        @staticmethod
        def peak_function(rate):
            def measure(file,centre):
                frame=round(centre*rate);file.seek(frame);a=file.read(1,dtype='float32',always_2d=True)
                return frame/rate,bool(np.any(a))
            return measure
    def buffer(samples):
        buf=BytesIO();sf.write(buf,samples,48000,format='WAV',subtype='FLOAT');buf.seek(0);return buf
    a=np.ones((48000,2),np.float32)*.1;blob=buffer(a)
    mapping=[{'beat':i,'source_seconds':i*.1,'output_seconds':i*.1}for i in range(9)]
    w={'trim_start_seconds':0.,'source_kick_alignment':{},'input_output_beat_mapping':{'head':mapping,'tail':[]}}
    index=SourcePreflightIndex(Stock(),digest_for_path=lambda path:hashlib.sha256(path.getvalue()).hexdigest());index.verified=True
    first=index.source_ceiling(w,48000,path=blob);blob.seek(0);second=index.source_ceiling(w,48000,path=blob)
    assert first==second and index.metrics['peak_calls']==7 and index.metrics['peak_hit']==7
    a[:]=0;changed=buffer(a);index.source_ceiling(w,48000,path=changed)
    assert index.metrics['peak_calls']==14


def test_exact_cue_advice_key_preserves_order_and_append():
    base={'pair':['A','B'],'bars':4,'failed_source':'A','failed_role':'tail','source_only_cue':20.,'source_only_binding':'x'}
    rows=[base,{**base,'failed_role':'head','failed_source':'B','source_only_cue':10.},{**base,'bars':8}]
    idx=CueAdviceIndex(rows);plan={'sections':{'A':{'end':20.},'B':{'start':10.}}};node={'method':'zhilin_power','bars':4}
    assert idx.select(plan,('A','B'),node)==rows[:2]
    rows.append({**base,'source_only_binding':'updated'});idx.refresh(rows)
    assert idx.select(plan,('A','B'),node)==[rows[0],rows[1],rows[3]]
    assert not idx.select(plan,('A','B'),{**node,'method':'native_switch'})


def test_clock_index_exact_alias_and_input_change():
    b={'dependencies':{'path':'X:/native/a.wav','times':[1.,2.,3.],'origin':0.,'band':None,'front_policy':'coherent-earlier-front-v2','ffmpeg':'ffmpeg'},'source_sha256':'2'*64,'engine':'exact'}
    value={'calibration':None};doc={'binding':b,'value':value,'value_sha256':_key(value)}
    idx=ClockReceiptIndex();idx.add_receipt(doc,filename=_key(b)+'.json')
    moved=deepcopy(b);moved['dependencies']['path']='X:/other/b.wav'
    assert idx.get(moved)==value
    changed=deepcopy(moved);changed['dependencies']['times'][0]+=.001
    assert idx.get(changed) is None
    changed=deepcopy(moved);changed['source_sha256']='a'*64
    assert idx.get(changed) is None
    with pytest.raises(RuntimeError):idx.add_receipt({**doc,'value_sha256':'wrong'})


def test_source_controls_failure_binding_preserves_full_map_and_bytes():
    from superdj.timing_safety import SourceWindowFailure
    dig={'X:/one.wav':'a'*64,'X:/copy.wav':'a'*64,'X:/drums.wav':'b'*64,'X:/changed.wav':'c'*64}
    memo=SourceControlsFailureMemo(dig.__getitem__,'same source_controls engine');calls=[]
    def refine_with_native_clock_recovery(*a,**kw):pass
    def old(stage,fn,path,warp,sr,evidence,**options):
        calls.append(path);warp['temporary_failed_control']=True
        raise SourceWindowFailure('immutable measured rate proof',role='head',evidence={'passed':False,'actual_rate':.91})
    def attempt(path,map0):
        with pytest.raises(SourceWindowFailure) as error:
            memo.call(old,'source_controls',refine_with_native_clock_recovery,path,deepcopy(map0),48000,{'head':{'path':'X:/drums.wav','source_start_seconds':0.}},enabled=True)
        assert error.value.evidence=={'passed':False,'actual_rate':.91}
    attempt('X:/one.wav',{'anchors':[1,2]});attempt('X:/copy.wav',{'anchors':[1,2]})
    assert calls==['X:/one.wav'] and memo.metrics['source_controls_refusal_hit']==1
    attempt('X:/copy.wav',{'anchors':[1,3]});attempt('X:/changed.wav',{'anchors':[1,2]})
    assert len(calls)==3
    # A mere service error or ambiguous refusal does not establish a proof.
    def faulty(*a,**k):raise RuntimeError('interrupted service')
    for _ in range(2):
        with pytest.raises(RuntimeError):memo.call(faulty,'source_controls',refine_with_native_clock_recovery,'X:/one.wav',{'anchors':[3,4]},48000,None,enabled=True)
    assert memo.metrics['source_controls_refusal_hit']==1


def test_missing_native_meter_mirrors_stock_resolution_and_never_invents_meter():
    assert missing_native_meter({'grid':{}})
    assert missing_native_meter({'grid':{'meter':0}})
    assert not missing_native_meter({'grid':{'meter':4}})
    # Stock _grid prefers the explicit field, then a declared metre, then a
    # complete accepted 4/4 neural decode. None of these is 'missing'.
    assert not missing_native_meter({'grid':{'meter':0,'meter_declared':4}})
    assert not missing_native_meter({'meter':4,'grid':{}})
    assert not missing_native_meter({'grid':{'metrical_decode':{'accepted':True,'meter':4}}})
    assert missing_native_meter({'grid':{'metrical_decode':{'accepted':False,'meter':4}}})
    # Other errors or declared non-4/4 must be handled by stock, not this
    # narrow optional-proof guard.
    assert not missing_native_meter({'grid':{'meter':'broken'}})
    assert not missing_native_meter({'grid':{'meter':3}})
