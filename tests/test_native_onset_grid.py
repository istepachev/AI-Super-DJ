"""Focused synthetic/metadata regressions for the source-clock contract."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import threading

import numpy as np
import pytest

from superdj import native_onset_grid as grid
from superdj import native_onset_references as refs
from superdj.timing_safety import SourceWindowFailure


def fixture_review(n=128,sr=8000):
    samples=[2000+i*4000 for i in range(n)];times=[s/sr for s in samples]
    obs=[{'beat_index':i,'grid_sample':s,'raw_front_sample':s,'source_primary_observed':True,
          'source_primary_within_3ms':True,'raw_front_offset_seconds':0.} for i,s in enumerate(samples)]
    e={'schema':grid.SCHEMA,'status':grid.CONFIRMED,'auto_applied':False,'source_sha256':'a'*64,
       'source_sample_rate':sr,'source_frames':samples[-1]+4000,'corrected_beat_samples':samples,'corrected_beats_seconds':times,
       'downbeat_indices':list(range(0,n,4)),'corrected_bpm':120.,'source_clock_period_seconds':.5,'causal_clock_intercept_seconds':.25,
       'observations':obs,'meter_evidence':{},'clock_evidence':{'low_peak_minus_upper_phase_seconds':.04},'coverage':{},'model_mapping':{},
       'reference_convention':{}}
    e['binding_sha256']=grid.evidence_binding(e);return e


def fixture_record():
    e=fixture_review();times=e['corrected_beats_seconds'];bars=times[::4]
    info={'status':'model_predicted','human_reviewed':False,'metrical_decode':{'accepted':True,'meter':4}}
    b,d,g,diag,e=grid.apply_model_review(e,[x+.001 for x in times],[x+.001 for x in bars],info,{'confidence':.81,'meter_consistency':.8})
    return {'id':'a','path':'source.flac','beats':b,'downbeats':d,'bpm':120.,'duration':e['source_frames']/e['source_sample_rate'],
        'grid_status':'model_predicted','grid':{**g,**diag},'grid_confidence':.81,'provenance':{'source_sha256':'a'*64},'native_onset_grid':e}


def test_canonical_template_exact_sample_and_short_prefix():
    sr=8000;x=np.zeros(4*sr,dtype=np.float32);rng=np.random.default_rng(42);at=sr
    x[at:at+220]=rng.normal(size=220)*np.exp(-np.arange(220)/55)
    signal=grid.causal_reference_band(x,sr);full,i=grid.reference_templates(signal,[1.],'full');short,j=grid.reference_templates(signal,[1.],'initial')
    assert i==j==[0] and full.shape==(1,456) and short.shape==(1,192)
    assert np.array_equal(full[:,:192],short)
    delay=13;y=np.zeros_like(x);y[delay:]=x[:-delay]
    rows=grid.match_reference_templates(y,sr,[1.000037],full)
    assert rows[0]['eligible'] and rows[0]['template_correlation']>=.90
    assert rows[0]['time']==(sr+delay)/sr


def test_existing_near_equivalent_fresh_grid_protected_without_fake_confidence():
    r=fixture_record();e=r['native_onset_grid']
    assert e['auto_applied'] and grid.confirmed_record(r) is e
    assert r['grid_confidence']==.81 and r['grid']['human_reviewed'] is False
    assert 'neural_beat_probability_by_beat' not in r['grid']
    assert e['original_model_grid']['beats_seconds'][0]==.251
    changed=deepcopy(r);changed['beats'][10]+=.002
    assert grid.confirmed_record(changed) is None
    altered=deepcopy(r);altered['native_onset_grid']['observations'][3]['raw_front_sample']+=1
    assert grid.confirmed_record(altered) is None
    explicit=deepcopy(r);explicit['kick_evidence']={'tail':{'path':'reviewed-drum.wav'}}
    assert grid.source_control_evidence(explicit,explicit['kick_evidence'])==explicit['kick_evidence']


def test_low_confidence_unmapped_neural_events_preserve_existing_local_route():
    e=fixture_review();x=e['corrected_beats_seconds'];info={'status':'model_predicted','human_reviewed':False}
    b,d,_,diag,out=grid.apply_model_review(e,[t+.020 for t in x],[t+.020 for t in x[::4]],info,{'confidence':.65})
    assert not out['auto_applied'] and b[0]==.270 and diag['confidence']==.65


def test_reviewed_equivalent_grid_protected_without_moving_user_anchors():
    e=fixture_review();native=e['corrected_beats_seconds'];reviewed=[t+.001 for t in native];bars=reviewed[::4]
    info={'status':'reviewed','human_reviewed':True,'meter_declared':4}
    bound=grid.bind_reviewed_source_clock(e,reviewed,bars,info)
    assert bound['auto_applied'] and bound['reviewed_grid_preserved'] and bound['reviewed_anchor_times_seconds']==reviewed
    r={'path':'source.flac','beats':reviewed,'downbeats':bars,'grid_status':'reviewed','grid':info,
       'provenance':{'source_sha256':'a'*64},'native_onset_grid':bound}
    assert grid.confirmed_record(r) is bound and grid.window_binding(bound,reviewed[12:45],48000)==(12,44)
    assert refs.source_observations(bound,12,44)[0]['nominal_source_seconds']==reviewed[13]
    assert not grid.bind_reviewed_source_clock(e,[t+.010 for t in native],[t+.010 for t in native[::4]],info)['auto_applied']
    explicit={**r,'kick_evidence':{'tail':{'path':'manual.wav'}}};assert grid.source_control_evidence(explicit,explicit['kick_evidence'])==explicit['kick_evidence']


def test_exact_source_window_skips_body_recalibration(monkeypatch):
    from superdj.source_clock import calibrate_render_windows
    from superdj import execution
    r=fixture_record();times=np.asarray(r['beats'][12:45]);window=SimpleNamespace(times=times.copy(),clock={'frames':768000,'duration_seconds':16.})
    monkeypatch.setattr(execution,'cached',lambda *a,**k:pytest.fail('Confirmed exact source window must not recalibrate against body'))
    records={'a':r,'b':{'id':'b','path':'b.wav'}};heads={'a':None,'b':None};tails={'a':window,'b':None}
    transitions=[{}];sections={'a':{'start':0.,'end':float(times[-1]),'locked_end':True}}
    result,reports=calibrate_render_windows(records,{},['a','b'],heads,tails,sections,transitions,[{}],ffmpeg='ffmpeg',directory=Path('.'))
    assert np.array_equal(window.times,times) and result['a']['end']==times[-1]
    assert reports['a']['tail']['source_clock_preconfirmed'] and transitions[0]['outgoing_native_clock']['boundary_locked']


def test_native_control_dispatch_preserves_modified_and_non_sync_legacy(monkeypatch):
    from superdj import native_control_recovery as recovery,kick_grid
    r=fixture_record();times=r['beats'][12:45];mapping=[{'beat':i,'source_seconds':t,'output_seconds':i*.5} for i,t in enumerate(times)]
    warp={'anchors':[{'role':'tail_sync_control'}],'input_output_beat_mapping':{'tail':mapping,'head':[{'beat':0,'source_seconds':10.,'output_seconds':0.}]}}
    old={'tail':{'path':'legacy-drums.wav','source_start_seconds':0.}}
    e=grid.source_control_evidence(r,old,ffmpeg='explicit-ffmpeg.exe');calls=[]
    def native(path,warp,rate,bound):calls.append(bound);return {'native':True}
    monkeypatch.setattr(refs,'refine_confirmed_native_grid',native)
    monkeypatch.setattr(kick_grid,'refine_source_controls',lambda *a,**k:pytest.fail('Exact confirmed source controls must not retime body'))
    assert recovery.refine_with_native_clock_recovery(None,warp,48000,e)=={'native':True}
    assert calls[0][0]['decoder_executable']=='explicit-ffmpeg.exe' and calls[0][1]=={'tail':(12,44)}
    assert calls[0][0]['legacy_sources']==old
    mapping[4]['source_seconds']+=.001
    monkeypatch.setattr(kick_grid,'refine_source_controls',lambda path,warp,sr,evidence:evidence)
    assert recovery.refine_with_native_clock_recovery(None,warp,48000,e)==old


def test_compact_source_bank_hit_and_lru_no_raw_pcm(monkeypatch):
    from superdj import resources
    monkeypatch.setattr(resources,'memory_policy',lambda:{'buffer_budget_bytes':1600}) # bank cap 100
    calls=[]
    def build(source,ffmpeg,g):
        calls.append(g['binding_sha256']);return {'bytes':60,'rows':{},'canonical':np.zeros((1,1),dtype=np.float32)}
    monkeypatch.setattr(refs,'_build_source_bank',build)
    s=SimpleNamespace(lock=threading.RLock(),memo={},count=lambda key:None)
    a={'source_sha256':'x','binding_sha256':'1','decoder_identity':{'sha256':'decoder'}}
    b={**a,'binding_sha256':'2'}
    first=refs.source_reference_bank('x','ffmpeg',a,s);assert refs.source_reference_bank('x','ffmpeg',a,s) is first
    refs.source_reference_bank('x','ffmpeg',b,s);refs.source_reference_bank('x','ffmpeg',a,s)
    assert calls==['1','2','1']
    state=s.memo[('native_onset_reference_bank_v3',)];assert state['bytes']==60 and len(state['entries'])==1


def test_canonical_artifacts_idempotent_exact_and_no_overwrite(tmp_path,monkeypatch):
    from superdj import storage_budget
    monkeypatch.setattr(storage_budget,'workstation_policy',lambda:{'storage_root':str(tmp_path),'storage_max_gb':1})
    requested=tmp_path/'canonical-front.npz';arr=np.arange(912,dtype=np.float32).reshape(2,456)
    path=Path(refs._save(requested,arr));assert Path(refs._save(requested,arr))==path
    other=Path(refs._save(requested,arr+1));assert path!=other
    with np.load(path) as a:assert np.array_equal(a['templates'],arr)
    with path.open('wb') as f:np.savez_compressed(f,templates=arr+2)
    with pytest.raises(ValueError,match='differs'):refs._save(requested,arr)
    with np.load(path) as a:assert np.array_equal(a['templates'],arr+2)


def test_source_known_contradiction_retained_and_unknown_not_primary():
    def observed(i,off=0.,visible=True):
        t=i*.5;a={'native_unique':True,'delay_seconds':0.};b={'native_unique':visible,'delay_seconds':0.}
        return {'relative_beat':i,'known_source_primary':True,'nominal_source_seconds':t,'tested_visibility':{
            'original_source_seconds':t+off,'prepared_absolute_seconds':t+off,'original_canonical':a,'prepared_canonical':b,
            'original_legacy':a,'prepared_legacy':a,'original_bass':a,'prepared_bass':a}}
    rows=[observed(i) for i in range(1,10)]+[{'relative_beat':10,'known_source_primary':False}]
    chosen,unknown=refs.decide_native_references(rows,'tail');assert len(chosen)==9 and len(unknown)==1
    rows[0]=observed(1,.004)
    with pytest.raises(SourceWindowFailure,match='contradicts'):refs.decide_native_references(rows,'tail')


def test_same_source_family_recovery_requires_real_repeated_waveform():
    from superdj.kick_grid import attack_band
    sr=8000;n=84;e=fixture_review(n,sr);a=np.zeros(e['source_frames'],dtype=np.float32);rng=np.random.default_rng(42)
    front=(.6*rng.normal(size=160)*np.exp(-np.arange(160)/55)).astype(np.float32)
    q=np.arange(640)/sr;low=(.8*np.sin(2*np.pi*78*q)*np.exp(-q*41)).astype(np.float32)
    for i,at in enumerate(e['corrected_beat_samples']):
        if i==31:continue
        a[at:at+len(front)]+=front;a[at+100:at+100+len(low)]+=low
    for o in e['observations']:
        o.update(holdout=(o['beat_index']//16)%4==3,low_eligible=o['beat_index']!=31,bright_support=True)
        if o['beat_index'] in (30,31):o['source_primary_observed']=False;o['source_primary_within_3ms']=False
    known=[o for o in e['observations'] if o['source_primary_observed']];times=[o['raw_front_sample']/sr for o in known]
    stereo=np.column_stack([a,a]);causal,g=grid.reference_templates(grid.causal_reference_band(stereo,sr),times);bass,g2=grid.reference_templates(attack_band(stereo,sr,(35,180)),times)
    assert g==g2==list(range(len(known)))
    native=grid.match_reference_templates(stereo,sr,times,causal)
    rows={o['beat_index']:{'array_index':i,'source_seconds':times[i],'canonical':refs._view(native[i],times[i])} for i,o in enumerate(known)}
    recovered,receipt=refs._recover_source_families(stereo,sr,e,known,causal,bass,rows)
    recovered_indices={x['observation']['beat_index'] for x in recovered}
    assert 30 in recovered_indices and 31 not in recovered_indices and receipt['no_lattice_refit']


@pytest.mark.parametrize('meter',[3,4])
def test_constant_source_requires_independent_meter_and_variable_not_invented(meter):
    # Ordinary source-only synthetic pattern with actual front and later body,
    # structural changes every four bars. No music/renderer used.
    sr=12000;n=144;period=.5;start=.21;length=round((start+n*period+.2)*sr);a=np.zeros(length,dtype=np.float32)
    for i in range(n):
        at=round((start+period*i)*sr);q=np.arange(80)/sr
        a[at:at+80]+=(.62*np.sin(2*np.pi*950*q)*np.exp(-q*330)).astype(np.float32)
        lo=at+round(.017*sr);q=np.arange(1000)/sr;a[lo:lo+1000]+=(.8*np.sin(2*np.pi*75*q)*np.exp(-q*37)).astype(np.float32)
        body=at+round(.10*sr);q=np.arange(round(.34*sr))/sr;f=(150,225,330,440)[(i//(4*meter))%4]
        a[body:body+len(q)]+=(.08*np.sin(2*np.pi*f*q)).astype(np.float32)
    old=[start+i*period+.020 for i in range(n)];downs=old[::meter]
    result=grid.review_source(a,sr,old,downs,120.,source_sha256='x'*64,beats_per_bar=meter)
    assert result['status']==grid.CONFIRMED
    assert result['downbeat_indices']==list(range(0,n+1,meter))
    assert result['meter_evidence'][f'phase_mod{meter}']==0
    info={'status':'model_predicted','human_reviewed':False,'metrical_decode':{'accepted':True,'meter':meter}}
    b,d,g,diag,saved=grid.apply_model_review(result,old,downs,info,{'confidence':.9})
    assert saved['auto_applied'] and diag['meter']==meter and d==b[::meter]
    rec={'beats':b,'downbeats':d,'grid_status':'model_predicted','grid':{**g,**diag},
        'provenance':{'source_sha256':'x'*64},'native_onset_grid':saved}
    assert grid.confirmed_record(rec)
    rec['grid']['meter']=7-meter
    assert not grid.confirmed_record(rec)
    incompatible={**info,'metrical_decode':{'accepted':True,'meter':7-meter}}
    assert not grid.apply_model_review(result,old,downs,incompatible,{'confidence':.9})[-1]['auto_applied']
    # One final grid quarter occurs in deliberate silent tail; it is a useful
    # inferred ordinal, explicitly not a measured physical kick.
    assert len(result['corrected_beat_samples'])==n+1 and abs(result['source_clock_period_seconds']-.5)<.0001
    assert result['coverage']['heldout_supported_within_3ms']>=8
    assert not result['observations'][-1]['source_primary_observed']
    assert all(r['raw_front_sample'] is not None for r in result['observations'] if r['source_primary_observed'])
    unsupported=grid.review_source(a,sr,old,downs,120.,source_sha256='x'*64,model_meter_accepted=False)
    assert unsupported['status']=='unconfirmed' and not unsupported.get('corrected_beat_samples')


def test_variable_source_not_forced_onto_constant_clock():
    sr=12000;n=100;times=[.2]
    for i in range(n-1):times.append(times[-1]+.45+.10*i/(n-2))
    audio=np.zeros(round((times[-1]+.3)*sr),dtype=np.float32)
    for i,t in enumerate(times):
        at=round(t*sr);x=np.arange(80)/sr;audio[at:at+80]+=(.60*np.sin(2*np.pi*950*x)*np.exp(-x*300)).astype(np.float32)
        start=at+round(.018*sr);x=np.arange(800)/sr;audio[start:start+800]+=(.8*np.sin(2*np.pi*75*x)*np.exp(-x*38)).astype(np.float32)
    result=grid.review_source(audio,sr,times,times[::4],120.,source_sha256='y'*64)
    assert result['status']=='unconfirmed' and not result.get('auto_applied') and not result.get('corrected_beat_samples')
