"""RAM-only deterministic route, planner and original acoustic gate tests."""
from dataclasses import replace
from contextlib import nullcontext
import copy
from unittest.mock import patch

import numpy as np
import pytest
from scipy.signal import butter, sosfiltfilt

from tools.transition_pipeline_v2 import phrase_bass_swap as swap
from superdj.kick_grid import template_attack_rows
from superdj.mixing import envelopes, validate_handoff_continuity
from superdj.sync import shared_clock
from tools.transition_pipeline_v2 import phrase_bass_swap_ladder as ladder


def geometry():
    sample_rate=8000;beats=32;clock=shared_clock(150,150,beats,sample_rate)
    frames=np.asarray(clock['beat_output_frames']);n=int(frames[-1]);phase=np.interp(np.arange(n),clock['output_frames'],clock['phase'])/beats;phase[-1]=1.
    warps={};binding={}
    for role,offset,source in [('tail',120.,80.),('head',1.,4.)]:
        mapping=[{'beat':i,'source_seconds':source+float(frame)/sample_rate,'output_seconds':offset+float(frame)/sample_rate}for i,frame in enumerate(frames)]
        warp={'input_output_beat_mapping':{role:mapping},'source_kick_alignment':{role:{'attack_templates_path':role+'-primary',
            'bass_attack_templates_path':role+'-bass','attack_band_hz':[100,1400],
            'events':[{'beat':i,'output_seconds':v['output_seconds']}for i,v in enumerate(mapping)if 0<i<beats],
            'native_mixture_reference':{'mixture_bass_visible_beats':list(range(1,beats))}}},
            'post_render_transient_audit':{'final':{'measured':[{'role':role,'beat':i,'view':view,'observed_seconds':mapping[i]['output_seconds'],
            'grid_output_seconds':mapping[i]['output_seconds'],'delay_seconds':0.}for i in range(1,beats)for view in ('primary','bass_body')]}}}
        warps[role]=warp;binding[role]={'id':role,'source_sha256':('a'if role=='tail'else'b')*64,'source_sample_rate':sample_rate}
    proof=swap.PhraseProof('head','head','b'*64,round(warps['head']['input_output_beat_mapping']['head'][16]['source_seconds']*sample_rate),sample_rate,
        'verse','chorus','reviewed-original-section-16',True,'downbeat','reviewed source structure')
    return sample_rate,clock,n,phase,warps,binding,proof


def test_phrase_evidence_and_exact_geometry():
    sr,clock,n,phase,warps,binding,proof=geometry();boundary=swap.choose_phrase_boundary(proof,clock,warps,binding,n=n,sample_rate=sr)
    assert boundary['beat']==16 and boundary['verified_source_coordinate']
    for invalid in [replace(proof,musical_phrase_verified=False),replace(proof,before='body'),replace(proof,source_frame=proof.source_frame+2),replace(proof,source_sha256='0'*64),replace(proof,grid_anchor='estimated')]:
        with pytest.raises(swap.UnqualifiedSwap):swap.choose_phrase_boundary(invalid,clock,warps,binding,n=n,sample_rate=sr)
    unmetered=replace(proof,source_frame=round(warps['head']['input_output_beat_mapping']['head'][17]['source_seconds']*sr))
    with pytest.raises(swap.UnqualifiedSwap):swap.choose_phrase_boundary(unmetered,clock,warps,binding,n=n,sample_rate=sr)
    changed=copy.deepcopy(warps);changed['head']['input_output_beat_mapping']['head'][16]['output_seconds']+=.004
    with pytest.raises(swap.UnqualifiedSwap):swap.choose_phrase_boundary(proof,clock,changed,binding,n=n,sample_rate=sr)


def test_nonoverlap_and_endpoints_preserve_ordinary_broad_route():
    sr,clock,n,phase,warps,binding,proof=geometry();boundary=swap.choose_phrase_boundary(proof,clock,warps,binding,n=n,sample_rate=sr)
    gains,report=swap.phrase_gains(n,sr,clock,phase,boundary)
    ordinary,_=envelopes(n,32,style='zhilin',beat_phase=phase)
    for band in ('mid','high'):
        for side in ('out','in'):np.testing.assert_array_equal(gains[band+'_'+side],ordinary[band+'_'+side])
    assert report['maximum_simultaneous_bass_gain_product']==0
    assert np.max(gains['bass_out']*gains['bass_in'])==0
    np.testing.assert_array_equal(gains['bass_out'],gains['drums_out']);np.testing.assert_array_equal(gains['bass_in'],gains['drums_in'])
    assert all(gains[key][0,0]==(key.endswith('_out')) for key in gains)
    assert all(gains[key][-1,0]==(key.endswith('_in')) for key in gains)
    assert report['incoming_full_frame']<=boundary['output_frame']-round(.003*sr)
    assert report['fade_frames_each']==round(.005*sr)
    assert np.all(gains['bass_out'][:report['start_frame']]==1)
    assert np.all(gains['bass_in'][report['incoming_full_frame']:]==1)
    assert np.max(abs(np.diff(gains['bass_in'][:,0])))<.05
    # The new route is explicitly distinct, not an alteration/override of the
    # unchanged stock ordinary continuity floor.
    with pytest.raises(ValueError):validate_handoff_continuity(gains,phase,32,style='zhilin')


def test_independent_timing_refuses_late_and_missing_required_initial_front():
    sr,clock,n,phase,warps,binding,proof=geometry()
    # Two independent measured decks may differ 4 ms where they never share
    # percussion. Each is still individually within 3 ms, and the actual
    # residual paired gate will be evaluated later on the real mixed PCM.
    for role,delay in [('tail',-.002),('head',.002)]:
        for row in warps[role]['post_render_transient_audit']['final']['measured']:
            row['observed_seconds']+=delay;row['delay_seconds']=delay
    result=swap.full_deck_timing(warps,clock,n=n,sample_rate=sr)
    assert result['actual_audible_paired_gate_required'] and result['passed']
    bad=copy.deepcopy(warps);bad['head']['post_render_transient_audit']['final']['measured'][0]['observed_seconds']+=.004
    with pytest.raises(swap.SwapRefused):swap.full_deck_timing(bad,clock,n=n,sample_rate=sr)
    missing=copy.deepcopy(warps);missing['head']['source_kick_alignment']['head']['native_mixture_reference']['initial_front_required_beats']=[8]
    with pytest.raises(swap.UnqualifiedSwap):swap.full_deck_timing(missing,clock,n=n,sample_rate=sr)


def test_catalogue_fresh_stage_and_advisory_unknown():
    nodes=[{'method':'sync_legacy','rank':1,'bars':32,'automatic_allowed':True,'variant_id':'original-32'},
           {'method':'bass_4beats','rank':2,'bars':32,'automatic_allowed':True,'variant_id':'ordinary'},
           {'method':'sync_legacy','rank':3,'bars':8,'automatic_allowed':True,'variant_id':'original-8'},
           {'method':'native_switch','rank':4,'automatic_allowed':True,'variant_id':'native'}]
    saved=copy.deepcopy(nodes)
    with pytest.raises(ValueError):ladder.extend_fresh_catalogue(nodes,fresh_build=False,dispatchers={swap.METHOD:ladder.dispatch_candidate})
    with pytest.raises(ValueError):ladder.extend_fresh_catalogue(nodes,fresh_build=True,dispatchers={})
    expanded=ladder.extend_fresh_catalogue(nodes,fresh_build=True,dispatchers={swap.METHOD:ladder.dispatch_candidate})
    assert nodes==saved and expanded[-1]['method']=='native_switch' and expanded[1]['method']==swap.METHOD
    assert [node['rank'] for node in expanded]==list(range(1,len(expanded)+1))
    selected=[node for node in expanded if node['method']==swap.METHOD];assert len(selected)==2
    assert all(node['maximum_attempts']==1 and not node['automatic_allowed'] for node in selected)
    assert selected[0]['variant_id']!=selected[1]['variant_id']
    sr,clock,n,phase,warps,binding,proof=geometry();node=selected[1] # eight bars
    assert ladder.preflight(node,proof=None,clock=clock,warps=warps,binding=binding,overlap_frames=n,sample_rate=sr)['status']=='UNKNOWN'
    assert ladder.preflight(node,proof=proof,clock=clock,warps=warps,binding=binding,overlap_frames=n,sample_rate=sr)['status']=='PASS'


def _synthetic_real_gate_case(*, leakage=False):
    sr,clock,n,phase,warps,binding,proof=geometry();frames=np.asarray(clock['beat_output_frames']);packet={};audio={};refs={}
    for role,side,f0 in [('tail','out',130.),('head','in',95.)]:
        pcm=np.zeros((n,2),dtype='float32');time=np.arange(round(.08*sr))/sr
        # Different non-periodic attack identities. Both are known synthetic
        # percussion; no source separation, files or real-music claims here.
        tone=np.exp(-time*50)*(.65*np.sin(2*np.pi*(f0*time-180*time*time))+.32*np.sin(2*np.pi*(430*time+310*time*time)))
        tone[0]=0.;tone*=np.minimum(1.,time*2400.)
        for index in frames[:-1]:pcm[index:index+len(tone),:]+=tone[:,None]
        role_warp=warps[role];mapping=role_warp['input_output_beat_mapping'][role];offset=mapping[0]['output_seconds'];centres=frames[1:-1]/sr
        reference_pcm=pcm
        attack_band=(300,1400) if leakage else (100,1400)
        if leakage:
            # Independently valid ±2 ms final attack timing. Their difference
            # is unacceptable *only where* both retained upper transients
            # remain audible. Feed the actual shifted PCM, not invented rows.
            pcm=np.roll(pcm,round(sr*(-.002 if side=='out' else .002)),axis=0)
            role_warp['source_kick_alignment'][role]['attack_band_hz']=list(attack_band)
        measured=[]
        for label,view,band in [('primary','primary',attack_band),('bass','bass_body',(35,180))]:
            filtered=sosfiltfilt(butter(3,band,btype='bandpass',fs=sr,output='sos'),reference_pcm.mean(axis=1))
            templates=np.array([filtered[frame-96:frame+360]for frame in frames[1:-1]],dtype=np.float64)
            refs[role+'-'+label]=templates
            rows=template_attack_rows(pcm,sr,centres,templates,minimum_correlation=.90 if label=='bass' else .65,attack_band_hz=band)
            assert sum(row['eligible'] for row in rows)>=8
            measured.extend({'role':role,'beat':i,'view':view,'observed_seconds':offset+row['time'],
                'grid_output_seconds':mapping[i]['output_seconds'],'delay_seconds':row['time']-centres[i-1]}
                for i,row in enumerate(rows,1) if row['eligible'])
        role_warp['post_render_transient_audit']['final']['measured']=measured
        drums=pcm*.55 if leakage else pcm
        audio[side]=pcm;zero=np.zeros_like(pcm);packet[side]={'final_deck_pcm_sha256':swap.pcm_sha256(pcm,sr),
            'estimated_not_ground_truth':True,'sample_rate':sr,'provenance':{'fixture':'known synthetic components'},
            'drums':drums,'drums_sha256':swap.pcm_sha256(drums,sr),'vocals':zero,'vocals_sha256':swap.pcm_sha256(zero,sr)}
        binding[role].update(final_overlap_pcm_sha256=swap.pcm_sha256(pcm,sr),warp_evidence_sha256=swap.warp_evidence_sha256(role_warp,role))
    return sr,clock,phase,warps,binding,proof,packet,audio,refs


def test_actual_original_source_aware_acoustic_gate_ram_only():
    sr,clock,phase,warps,binding,proof,packet,audio,refs=_synthetic_real_gate_case()
    from superdj import percussion
    # Replace only file-backed template loading, not the timing estimator.
    # Disallow any use of the heavyweight fallback; a real acoustic pass
    # must be obtained from these actual synthetic PCM samples.
    with patch.object(np,'load',side_effect=lambda name:nullcontext({'templates':refs[name]})),patch.object(percussion,'final_drum_estimates',side_effect=AssertionError('unexpected heavy fallback')):
        result,report=ladder.dispatch_candidate(ladder._variant(8),audio['out'],audio['in'],sr,clock=clock,phase=phase,warps=warps,binding=binding,proof=proof,stem_packet=packet,directory=None)
    assert report['passed'] and report['actual_blended_timing']['executed']
    assert report['stock_timing_tolerance_seconds']==.003 and report['local_rhythm_coverage']['passed']
    assert report['energy']['passed'] and report['vocals']['passed']
    assert report['actual_blended_timing']['paired_source_front_audit']['coincident_source_beats']==0
    split=report['phrase_boundary']['output_frame'];assert np.max(abs(result[:split-sr//8]-audio['out'][:split-sr//8]))<1e-6
    assert np.max(abs(result[split+sr//8:]-audio['in'][split+sr//8:]))<1e-6
    changed=audio['in'].copy();changed[100,0]+=.01
    with pytest.raises(swap.UnqualifiedSwap,match='does not bind'):
        swap.render_candidate(audio['out'],changed,sr,clock=clock,phase=phase,warps=warps,binding=binding,proof=proof,stem_packet=packet,directory=None)


def test_retained_upper_attacks_still_face_actual_paired_gate():
    sr,clock,phase,warps,binding,proof,packet,audio,refs=_synthetic_real_gate_case(leakage=True)
    assert swap.full_deck_timing(warps,clock,n=len(audio['out']),sample_rate=sr)['passed']
    from superdj import percussion
    with patch.object(np,'load',side_effect=lambda name:nullcontext({'templates':refs[name]})),patch.object(percussion,'final_drum_estimates',side_effect=AssertionError('unexpected heavy fallback')):
        with pytest.raises(swap.SwapRefused) as exc:
            ladder.dispatch_candidate(ladder._variant(8),audio['out'],audio['in'],sr,clock=clock,phase=phase,warps=warps,binding=binding,proof=proof,stem_packet=packet,directory=None)
    assert exc.value.evidence['stage']=='actual own routed paired percussion fronts'
    assert exc.value.evidence['maximum_pair_error_seconds']>.003


def test_own_estimated_family_uses_exact_routed_component_not_raw_or_other_deck():
    sr,clock,n,phase,warps,binding,proof=geometry()
    from superdj import kick_grid, percussion
    actual={'checks':[
        {'role':'tail','recognized':[{'seconds':.4}], 'attack_band_hz':[100,1400]},
        {'role':'head:estimated_primary','recognized':[{'seconds':6.4}], 'attack_band_hz':[100,1400]},
        {'role':'head:estimated_bass','recognized':[{'seconds':6.4}], 'attack_band_hz':[35,180]},
    ]}
    head=warps['head']['source_kick_alignment']['head']
    head['estimated_drum_attack_templates_path']='native-estimated-primary'
    head['estimated_drum_bass_attack_templates_path']='native-estimated-bass'
    components={role:np.full((n,2),i,dtype='float32') for i,role in enumerate(('tail','head'),1)}
    estimates={'drums_out':components['tail']*.1,'drums_in':components['head']*.1}
    provenance=[{'role':side,'estimated_not_ground_truth':True,
                 'final_deck_pcm_sha256':swap.pcm_sha256(components[role],sr), 'provenance':{'fixture':'own estimate'}}
                for role,side in (('tail','out'),('head','in'))]
    templates=np.zeros((31,32),dtype='float32');calls=[]
    def find(audio,rate,centres,references,*,minimum_correlation,attack_band_hz):
        calls.append((float(audio.max()),minimum_correlation,list(attack_band_hz)))
        # The native raw template is only recognizable in the own raw PCM.
        # The estimated templates are not recognizable in full raw PCM.
        good=np.isclose(audio.max(),1.) if len(calls)==1 else np.isclose(audio.max(),.2)
        return [{'eligible':bool(good),'time':t,'template_correlation':.96,
                 'alternative_peak_margin':.20} for t in centres]
    with patch.object(np,'load',side_effect=lambda name:nullcontext({'templates':templates})), \
            patch.object(kick_grid,'template_attack_rows',side_effect=find), \
            patch.object(percussion,'final_drum_estimates',return_value=(estimates,provenance)) as fresh:
        report=swap.audit_own_routed_fronts(components,warps,actual,sr,directory='fixture')
    assert report['passed'] and len(report['checks'])==3 and report['tolerance_seconds']==.003
    assert fresh.call_count==1
    assert fresh.call_args.args[0] is components['tail'] and fresh.call_args.args[1] is components['head']
    assert calls[0]==(1.,.65,[100,1400])
    assert all(np.isclose(c[0],.2) for c in calls[1:]) and calls[1][1]==.65 and calls[2][1]==.90
    assert report['checks'][0]['fresh_own_estimated_percussion_provenance'] is None
    assert report['checks'][1]['fresh_own_estimated_percussion_provenance']['final_deck_pcm_sha256']==swap.pcm_sha256(components['head'],sr)


def test_own_estimated_family_missing_wrong_or_late_evidence_cannot_pass():
    sr,clock,n,phase,warps,binding,proof=geometry()
    from superdj import kick_grid, percussion
    actual={'checks':[{'role':'tail:estimated_bass','recognized':[{'seconds':.4}], 'attack_band_hz':[35,180]}]}
    warps['tail']['source_kick_alignment']['tail']['estimated_drum_bass_attack_templates_path']='native-estimated-bass'
    components={role:np.full((n,2),i,dtype='float32') for i,role in enumerate(('tail','head'),1)}
    estimates={'drums_out':components['tail']*.1,'drums_in':components['head']*.1}
    provenance=[{'role':side,'estimated_not_ground_truth':True,
                 'final_deck_pcm_sha256':swap.pcm_sha256(components[role],sr), 'provenance':{'fixture':'own estimate'}}
                for role,side in (('tail','out'),('head','in'))]
    templates=np.zeros((31,32),dtype='float32')
    def find(eligible,delay):
        return lambda audio,rate,centres,references,**kw: [{'eligible':eligible,'time':t+delay,
            'template_correlation':.99,'alternative_peak_margin':.2}for t in centres]
    with patch.object(np,'load',side_effect=lambda name:nullcontext({'templates':templates})), \
            patch.object(percussion,'final_drum_estimates',return_value=(estimates,provenance)), \
            patch.object(kick_grid,'template_attack_rows',side_effect=find(False,.001)):
        with pytest.raises(swap.UnqualifiedSwap) as e:
            swap.audit_own_routed_fronts(components,warps,actual,sr,directory='fixture')
    assert e.value.evidence['role']=='tail:estimated_bass' and e.value.evidence['minimum_correlation']==.90
    assert e.value.evidence['musical_refusal_proven'] is False and np.isclose(e.value.evidence['candidate_delay_seconds'],.001)
    with patch.object(np,'load',side_effect=lambda name:nullcontext({'templates':templates})), \
            patch.object(percussion,'final_drum_estimates',return_value=(estimates,provenance)), \
            patch.object(kick_grid,'template_attack_rows',side_effect=find(True,.004)):
        with pytest.raises(swap.SwapRefused) as e:
            swap.audit_own_routed_fronts(components,warps,actual,sr,directory='fixture')
    assert e.value.evidence['stage']=='actual own routed individual percussion front' and np.isclose(e.value.evidence['observed_delay_seconds'],.004)
    changed=copy.deepcopy(provenance);changed[0]['final_deck_pcm_sha256']='0'*64
    with patch.object(np,'load',side_effect=lambda name:nullcontext({'templates':templates})), \
            patch.object(percussion,'final_drum_estimates',return_value=(estimates,changed)), \
            patch.object(kick_grid,'template_attack_rows',side_effect=AssertionError('wrong identity must not reach recognition')):
        with pytest.raises(swap.UnqualifiedSwap) as e:
            swap.audit_own_routed_fronts(components,warps,actual,sr,directory='fixture')
    assert e.value.evidence['actual_own_pcm_sha256']=='0'*64 and not e.value.evidence['musical_refusal_proven']


def test_nonowner_gap_requires_actual_quiet_in_both_estimated_bands():
    sr,clock,phase,warps,binding,proof,packet,audio,refs=_synthetic_real_gate_case()
    from superdj import percussion
    # Observed owner timing stays real; selected unrecognized nonowner has
    # exact known synthetic quiet drum output. A second run supplies loud
    # residual drums on the very same phrase/gain geometry.
    clock_frames=clock['beat_output_frames'];candidate=20;time=clock_frames[candidate]/sr
    gains,_=swap.phrase_gains(len(audio['out']),sr,clock,phase,{'beat':16,'output_frame':clock_frames[16]})
    _,components=swap.routed_components(audio['out'],audio['in'],sr,gains,packet['out']['drums'],packet['in']['drums'])
    actual={'checks':[{'role':'tail','recognized':[{'seconds':clock_frames[1]/sr}],'attack_band_hz':[100,1400]}],
            'unverified_routed_source_signatures':[{'role':'tail','seconds':time}]}
    provenance=[{'role':side,'estimated_not_ground_truth':True,'final_deck_pcm_sha256':swap.pcm_sha256(components[role],sr),'provenance':{'fixture':'separate exact source'}}for role,side in (('tail','out'),('head','in'))]
    native={side:packet[side]['drums'] for side in ('out','in')}
    for residual,expected in ((np.zeros_like(audio['out']),True),(audio['out'],False)):
        estimate={'drums_out':residual,'drums_in':audio['in']}
        with patch.object(np,'load',side_effect=lambda name:nullcontext({'templates':refs[name]})),patch.object(percussion,'final_drum_estimates',return_value=(estimate,provenance)):
            audited=swap.audit_own_routed_fronts(components,warps,actual,sr,directory='fixture',quiet_reference_stems=native,gains=gains)
        assert (candidate in audited['nonowner_quiet_estimate_beats']['tail']) is expected
