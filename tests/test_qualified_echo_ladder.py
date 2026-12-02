"""Check numeric equivalence of portable recipes and stock pre-routed voice audit."""
import copy
from unittest.mock import patch
from contextlib import nullcontext

import numpy as np
from scipy.signal import butter,sosfiltfilt,resample_poly
import pytest

from superdj import mixing, transition_quality
from superdj.percussion import verification_components
from superdj.sync import shared_clock
from tools.transition_pipeline_v2 import qualified_echo_recipes as q,qualified_echo_ladder as ladder,phrase_bass_swap_ladder as swap
from tools.transition_pipeline_v2.rhythm_loop_effect import wet_percussion_loop


def fixture():
    sr=16000;clock=shared_clock(160,160,32,sr);n=clock['frames'];phase=np.interp(np.arange(n),clock['output_frames'],clock['phase'])/clock['beats'];phase[-1]=1.
    gains,_=mixing.envelopes(n,32,beat_phase=phase,style='zhilin');t=np.arange(n)/sr
    stereo=lambda x:np.column_stack((x,x*.95)).astype('float32')
    va=stereo(.12*np.sin(2*np.pi*1980*t));vb=stereo(.10*np.sin(2*np.pi*2270*t+.3))
    A=stereo(.23*np.sin(2*np.pi*220*t)+.11*np.sin(2*np.pi*2700*t))+va;B=stereo(.21*np.sin(2*np.pi*190*t)+.13*np.sin(2*np.pi*2500*t))+vb
    return sr,clock,phase,gains,A,B,va,vb


def original_frequency(source,phase,clock,sr):
    n=len(source);cap=round(2*60/clock['end_bpm']*sr);delay=round(.5*60/clock['end_bpm']*sr);at=int(.70*n)
    s=sosfiltfilt(butter(3,[1800,6200],btype='bandpass',fs=sr,output='sos'),source[at:at+cap],axis=0).astype(np.float32)
    s*=np.sin(np.linspace(0,np.pi,len(s)))[:,None];wet=np.zeros((n,2),np.float32)
    for k in range(1,7):
        start=at+k*delay;end=min(n,start+len(s))
        if end>start:wet[start:end]+=s[:end-start]*.60**(k-1)
    p=np.clip((phase-.88)/(1-.88),0,1);return (wet*.30*(1-(p*p*(3-2*p))[:,None])).astype(np.float32)


def original_vocal(source,phase,clock,sr):
    n=len(source);cap=round(2*60/clock['end_bpm']*sr);delay=round(.5*60/clock['end_bpm']*sr);at=int(.27*n)
    capture=sosfiltfilt(butter(3,[1750,6500],'bandpass',fs=sr,output='sos'),source[at:at+cap],axis=0).astype(np.float32)
    capture*=np.sin(np.linspace(0,np.pi,len(capture)))[:,None];wet=np.zeros_like(source)
    for k in range(1,7):
        first=at+k*delay;end=min(n,first+len(capture))
        if first<end:wet[first:end]+=capture[:end-first]*(.55**(k-1))
    p=np.clip((phase-.43)/(.56-.43),0,1);return (wet*.32*(1-(p*p*(3-2*p))[:,None])).astype(np.float32)


def test_frequency_and_vocal_recipes_match_controls_exactly():
    sr,c,p,g,A,B,va,vb=fixture();base=verification_components(A,B,sr,g,bass_hz=180.)
    f=q.recipe(q.FREQUENCY,A,B,va,vb,sr,phase=p,clock=c,gains=g);wet=original_frequency(A,p,c,sr)
    np.testing.assert_array_equal(f['wet'],wet);np.testing.assert_array_equal(f['mixed'],base['tail']+wet+base['head'])
    assert np.max(abs(wet))>1e-5 and not wet[0].any() and not wet[-1].any()
    v=q.recipe(q.VOCAL,A,B,va,vb,sr,phase=p,clock=c,gains=g);wet=original_vocal(va,p,c,sr)
    def ramp(a,b):
        x=np.clip((p-a)/(b-a),0,1);return (x*x*(3-2*x))[:,None]
    keep_a=1-ramp(.20,.45);keep_b=ramp(.55,.80)
    components=verification_components((A-va*(1-keep_a)).astype('float32'),(B-vb*(1-keep_b)).astype('float32'),sr,g,bass_hz=180.)
    np.testing.assert_array_equal(v['wet'],wet);np.testing.assert_array_equal(v['mixed'],components['tail']+wet+components['head'])
    assert np.max(abs(wet))>1e-5 and not wet[0].any() and not wet[-1].any()
    for result in (f,v):
        np.testing.assert_allclose(result['mixed'][0],A[0],atol=2e-6,rtol=0)
        np.testing.assert_allclose(result['mixed'][-1],B[-1],atol=2e-6,rtol=0)


def test_voice_audit_same_as_stock_unity_without_monkeypatch():
    sr,c,p,g,A,B,va,vb=fixture();unity=np.ones((len(A),1),np.float32)
    for method in (q.FREQUENCY,q.VOCAL):
        r=q.recipe(method,A,B,va,vb,sr,phase=p,clock=c,gains=g)
        with patch.object(mixing,'recorded_envelopes',return_value=({'mid_out':unity,'mid_in':unity},{})):
            stock=transition_quality.audit_vocals(A,B,r['mixed'],sr,r['out_voice'],r['in_voice'],{'beats':32},style='zhilin',beat_phase=p)
        assert q.audit_actual_routed_vocals(r['mixed'],r['out_voice'],r['in_voice'],sr)==stock


def test_real_native_wet_loop_mathematics_and_conservative_possible_voice():
    sr,c,p,g,A,B,va,vb=fixture();step=int(c['beat_output_frames'][1]);rng=np.random.default_rng(83)
    native=np.zeros(step,'float32');duration=round(.045*sr);pulse=rng.normal(0,.2,duration).astype('float32')*np.hanning(duration).astype('float32');native[:len(pulse)]=pulse
    source=np.tile(native,20);source=np.column_stack((source,source));sx=np.arange(2,19)*step
    packet={'source':source,'source_origin_frame':0,'source_frames':sx.tolist(),'known_beats':set(range(1,16))}
    wet,proof=wet_percussion_loop(source,source_origin_frame=0,source_frames=sx,known_beats=set(range(1,16)),target_frames=c['beat_output_frames'],sample_rate=sr)
    expected=wet+original_frequency(wet,p,c,sr)
    actual=q.recipe(q.LOOP,A,B,va,vb,sr,phase=p,clock=c,gains=g,loop_packet=packet)
    np.testing.assert_array_equal(actual['wet'],expected);assert actual['loop_proof']==proof and actual['wet_as_possible_voice_conservative']
    np.testing.assert_array_equal(actual['out_voice'],q.route_voice(va,g,'out',sr)+expected)
    assert all(row['maximum_error_seconds']<=.003 for row in proof['wet_clock_audits'])


def test_catalogue_order_and_qualified_limit():
    old=[{'method':'sync_legacy','bars':32,'rank':1,'variant_id':'orig','automatic_allowed':True},
         {'method':'echo_bridge','rank':2,'variant_id':'old-echo','automatic_allowed':True},
         {'method':'native_switch','rank':3,'variant_id':'terminal','automatic_allowed':True}]
    registered={m:ladder.dispatch_candidate for m in q.METHODS};registered[swap.METHOD]=swap.dispatch_candidate
    snapshot=copy.deepcopy(old);new=ladder.extend_fresh_effect_catalogue(old,fresh_build=True,dispatchers=registered)
    assert snapshot==old and new[-1]['method']=='native_switch';assert [n['method'] for n in new[-4:-1]]==list(q.METHODS)
    assert [r['variant_id']for r in new if r['method']not in {*q.METHODS,swap.METHOD}]==[r['variant_id']for r in old]
    assert all(r['maximum_attempts']==1 and not r['automatic_allowed']for r in new if r['method']in q.METHODS)
    with pytest.raises(ValueError):ladder.extend_fresh_effect_catalogue(old,fresh_build=False,dispatchers=registered)
    transition={'tempo_technique':'shared_phase_sync','shared_clock':{'beats':32},'finite_recipe_actual_mid_mode':'legacy','frequency_processing':{'bass_hz':180.}}
    loop=new[-3];assert loop['method']==q.LOOP
    assert ladder.preflight(loop,transition=transition,sample_rate=48000,has_voices=True,has_loop_packet=False)['status']=='UNKNOWN'
    assert ladder.preflight(loop,transition=transition,sample_rate=48000,has_voices=True,has_loop_packet=True)['status']=='PASS'


def test_dispatch_actual_stock_gates_ram_only():
    from superdj import percussion
    from superdj.kick_grid import template_attack_rows
    from tools.transition_pipeline_v2.phrase_bass_swap import pcm_sha256,warp_evidence_sha256
    sr=48000;clock=shared_clock(180,180,32,sr);n=clock['frames'];frames=np.asarray(clock['beat_output_frames']);t=np.arange(n)/sr
    phase=np.interp(np.arange(n),clock['output_frames'],clock['phase'])/clock['beats'];phase[-1]=1.
    transition={'from':'out','to':'in','tempo_technique':'shared_phase_sync','beats':32,'shared_clock':clock,
        'finite_recipe_actual_mid_mode':'legacy','frequency_processing':{'bass_hz':180.},'vocal_processing':{'executed':False}}
    gains,_=mixing.recorded_envelopes(n,32,transition,style='zhilin',beat_phase=phase)
    clips=[];binding={};arrays={};voices={};refs={}
    for side,role in [('out','tail'),('in','head')]:
        voice=np.repeat((.018*np.sin(2*np.pi*2400*t))[:,None],2,axis=1).astype('float32')
        pcm=np.repeat((.04*np.sin(2*np.pi*2880*t))[:,None],2,axis=1).astype('float32')+voice
        x=np.arange(round(.08*sr))/sr;hit=np.exp(-x*50)*(.65*np.sin(2*np.pi*(120*x-160*x*x))+.32*np.sin(2*np.pi*(430*x+310*x*x)))
        hit*=np.minimum(1.,x*2400.);hit=hit.astype('float32')
        for frame in frames[:-1]:pcm[frame:frame+len(hit)]+=hit[:,None]
        origin=12. if side=='out'else .5
        mapping=[{'beat':j,'output_seconds':origin+f/sr,'source_seconds':4.+f/sr}for j,f in enumerate(frames)]
        events=[{'beat':j,'output_seconds':mapping[j]['output_seconds'],'source_seconds':mapping[j]['source_seconds']}for j in range(1,32)];measured=[]
        source={'events':events,'attack_templates_path':role+'-primary','bass_attack_templates_path':role+'-bass','attack_band_hz':[100,1400],
            'native_mixture_reference':{'mixture_bass_visible_beats':list(range(1,32))}}
        for name,view,band in [('primary','primary',(100,1400)),('bass','bass_body',(35,180))]:
            filtered=sosfiltfilt(butter(3,band,btype='bandpass',fs=8000,output='sos'),resample_poly(pcm.mean(axis=1),1,6))
            templates=np.array([filtered[round(f/6)-96:round(f/6)+360]for f in frames[1:-1]])
            refs[role+'-'+name]=templates
            rows=template_attack_rows(pcm,sr,frames[1:-1]/sr,templates,minimum_correlation=.90 if name=='bass'else .65,attack_band_hz=band)
            measured.extend({'role':role,'beat':j,'view':view,'observed_seconds':origin+r['time'],'grid_output_seconds':mapping[j]['output_seconds'],
                'delay_seconds':r['time']-frames[j]/sr}for j,r in enumerate(rows,1) if r['eligible'])
        warp={'input_output_beat_mapping':{role:mapping},'source_kick_alignment':{role:source},
            'post_render_transient_audit':{'final':{'measured':measured,'unverified':[]}}}
        clips.append({'id':side,'warp':warp});arrays[side]=pcm;voices[side]=voice
        binding[role]={'id':side,'final_overlap_pcm_sha256':pcm_sha256(pcm,sr),'warp_evidence_sha256':warp_evidence_sha256(warp,role),
            'voice_pcm_sha256':pcm_sha256(voice,sr),'voice_provenance':'synthetic fixture known component'}
    # Bypass only resource admission and template file I/O in this RAM test;
    # actual DSP, stock timing and all final acoustic checks run unchanged.
    step=int(frames[1]);rng=np.random.default_rng(91);native_beat=np.zeros(step,'float32');length=round(.045*sr)
    native_beat[:length]=rng.normal(0,.12,length).astype('float32')*np.hanning(length).astype('float32')
    native_mono=np.tile(native_beat,30);native_stereo=np.column_stack((native_mono,native_mono))
    tail_map=clips[0]['warp']['input_output_beat_mapping']['tail'];sx=[round(p['source_seconds']*sr)for p in tail_map[:17]]
    native_key='a'*64;binding['tail']['prepared_drum_sha256']=native_key
    packet={'source':native_stereo,'source_origin_frame':0,'source_frames':sx,'known_beats':set(range(1,32)),
        'source_pcm_sha256':pcm_sha256(native_stereo,sr),'source_track_id':'out','prepared_drum_sha256':native_key,'sample_rate':sr}
    with patch.object(ladder,'_require_admitted_session'),patch.object(np,'load',side_effect=lambda k:nullcontext({'templates':refs[k]})),patch.object(percussion,'final_drum_estimates',side_effect=AssertionError('heavy fallback forbidden')):
        for method in q.METHODS:
            mixed,report=ladder.dispatch_candidate(ladder._variant(method),arrays['out'],arrays['in'],sr,phase=phase,gains=gains,clips=clips,transition=transition,
                binding=binding,vocal_out=voices['out'],vocal_in=voices['in'],loop_packet=packet if method==q.LOOP else None,directory=None)
            assert report['passed'] and report['combined_front']['result']['measurement_limit_seconds']==.003
            assert all(report[k]['passed']for k in ('continuity','energy','impulse','local','coverage','voice','combined_front'))
