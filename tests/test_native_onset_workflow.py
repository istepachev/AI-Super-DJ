"""A new physical grid must invalidate timing proofs, not unrelated source bytes."""
from copy import deepcopy
from pathlib import Path
import numpy as np
import pytest
import soundfile as sf

from superdj import programme
from superdj.execution import stage_fingerprint


def test_programme_recovery_is_bound_to_physical_onset_evidence():
    source = {'id': 'a', 'path': 'a.wav', 'bpm': 120., 'beats': [0., .5, 1.],
              'downbeats': [0.], 'duration': 240., 'grid': {'meter': 4},
              'provenance': {'source_sha256': 'a' * 64}}
    revised = deepcopy(source)
    revised['native_onset_grid'] = {'schema': 'superdj-native-onset-grid-v1',
                                    'fixture_evidence': 'a'}
    second = deepcopy(revised)
    second['native_onset_grid']['fixture_evidence'] = 'b'
    other = {**source, 'id': 'b', 'path': 'b.wav',
             'provenance': {'source_sha256': 'b' * 64}}
    plan = {'order': ['a', 'b'], 'edges': [{'from': 'a', 'to': 'b'}],
            'sections': {'a': {'start': 0., 'end': 200.}, 'b': {'start': 0., 'end': 200.}}}
    assert programme._structural_context(source, 44100) != programme._structural_context(revised, 44100)
    assert programme._structural_context(revised, 44100) != programme._structural_context(second, 44100)
    assert programme._physical(plan, [source, other], 44100) != programme._physical(plan, [revised, other], 44100)
    assert programme._physical(plan, [revised, other], 44100) != programme._physical(plan, [second, other], 44100)


def test_native_onset_dependency_invalidates_timing_but_not_decode(monkeypatch):
    import superdj

    source = Path(superdj.__file__).parent
    native = source / 'native_onset_grid.py'
    assert native.is_file()
    stages = ('decode', 'analysis', 'clip', 'overlap', 'native_clock', 'source_controls', 'source_references', 'sync_windows')
    before = {name: stage_fingerprint(name, source) for name in stages}
    original = Path.read_bytes

    def altered(path):
        value = original(path)
        if path == native:
            value += b'\n# changed onset implementation\n'
        return value

    monkeypatch.setattr(Path, 'read_bytes', altered)
    after = {name: stage_fingerprint(name, source) for name in stages}
    assert before['decode'] == after['decode']
    assert all(before[name] != after[name] for name in stages if name != 'decode')


def test_master_preserves_canonical_mixed_fronts_and_refuses_a_late_front(tmp_path):
    from superdj.integrity import verify_master_rhythm

    rate=8000
    audio=np.zeros((4*rate,2),dtype=np.float32)
    rng=np.random.default_rng(954)
    for in_seconds in (1,2):
        # Distinct rapid leading waveform, followed by slower low-frequency body.
        t=np.arange(640)/rate
        pulse=(.25*rng.normal(size=len(t))*np.exp(-t/.006)+
               .25*np.sin(2*np.pi*100*t)*np.exp(-t/.045)).astype(np.float32)
        i=in_seconds*rate
        audio[i:i+len(pulse)]=pulse[:,None]
    reference=tmp_path/'premix.wav';master=tmp_path/'master.wav'
    sf.write(reference,audio,rate,subtype='FLOAT')
    sf.write(master,audio*.8,rate,subtype='FLOAT')
    tracks=[];checks=[]
    for identity,role,when in [('a','tail',1.),('b','head',2.)]:
        point={'role':role,'grid_output_seconds':when,'delay_seconds':0.}
        tracks.append({'id':identity,'set_start_seconds':0.,'warp':{'post_render_transient_audit':{
            'final':{'maximum_measured_drift_seconds':0.,'measured':[point]}}}})
        checks.append({'role':role+':canonical_initial_front','recognized':[
            {'seconds':when,'delay_seconds':0.,'raw_mixture_identity_confirmed':True}]})
    rendered={'tracks':tracks,'transitions':[{'from':'a','to':'b','tempo_technique':'shared_phase_sync',
              'set_start_frame':0,'set_end_frame':len(audio),'blended_front_audit':{'checks':checks}}]}
    report=verify_master_rhythm(reference,master,rendered)
    canonical=report['transitions'][0]['canonical_mixed_fronts']
    assert len(canonical)==2
    assert all(len(row['views'])==2 and row['maximum_additional_delay_seconds']==0 for row in canonical)
    bad=np.roll(audio,round(rate*.006),axis=0)*.8
    sf.write(master,bad,rate,subtype='FLOAT')
    with pytest.raises(ValueError,match='canonical percussion'):
        verify_master_rhythm(reference,master,rendered)


def test_missing_canonical_primary_rejects_physical_source_time_even_if_renumbered():
    from superdj.recovery import unsupported_attack_events
    from superdj.constant_phase import _coverage

    events=[{'beat':i,'source_seconds':100+i*.5} for i in range(1,11)]
    source={'events':events,'native_mixture_reference':{'canonical_primary_required_beats':[9]}}
    warp={'source_kick_alignment':{'head':source}}
    measured=[{'role':'head','beat':i,'view':'primary','delay_seconds':0.} for i in range(1,9)]
    audit={'measured':measured}
    assert unsupported_attack_events({'warp':warp,'final_attack':audit},'head')==[104.5]
    # Eight nearby primary observations do not supersede the missing one.
    assert not _coverage(audit,warp,final_endpoint=True)
    audit={'measured':measured+[{'role':'head','beat':9,'view':'primary','delay_seconds':0.}]}
    assert _coverage(audit,warp,final_endpoint=True)


def test_supplemental_estimate_witness_reports_its_own_native_position():
    from superdj.recovery import unsupported_attack_events
    from superdj.constant_phase import _coverage

    source={'events':[{'beat':i,'source_seconds':100+i*.5} for i in range(1,11)],
            'native_estimate_witnesses':{'events':[{'beat':9,'source_seconds':104.525}],
            'required_mixture_beats':[9],'required_estimated_beats':[9]}}
    warp={'source_kick_alignment':{'head':source}}
    primary=[{'role':'head','beat':i,'view':'primary','delay_seconds':0.} for i in range(1,11)]
    audit={'measured':primary}
    assert unsupported_attack_events({'warp':warp,'final_attack':audit},'head')==[104.525]
    assert not _coverage(audit,warp,final_endpoint=True)
    witness=[{'role':'head','beat':9,'view':view,'witness_only':True,'delay_seconds':0.}
             for view in ('native_estimate_mixture','native_estimate_estimated')]
    assert _coverage({'measured':primary+witness},warp,final_endpoint=True)


def test_source_only_known_contradiction_retains_physical_time_not_unknowns():
    from superdj.recovery import unsupported_attack_events
    evidence={'failed_role':'tail','source_timing_evidence':{'native_contradictions':[
        {'tested_visibility':{'original_source_seconds':133.021}}],
        'unverified_source_observations':[{'tested_visibility':{'original_source_seconds':150.}}]}}
    assert unsupported_attack_events(evidence,'tail')==[133.021]
    assert unsupported_attack_events(evidence,'head')==[]
    estimated={'failed_role':'tail','source_timing_evidence':{'candidate_source_seconds':135.04,
        'original_mixture_reference':{'native_unique':True,'delay_seconds':.012}}}
    assert unsupported_attack_events(estimated,'tail')==[135.04]


def test_master_witness_keeps_body_time_separate_from_primary_clock():
    from superdj.integrity import _master_native_estimate_witnesses
    sr=8000;when=1.026
    audio=np.zeros((3*sr,2),dtype=np.float32)
    t=np.arange(round(.09*sr))/sr
    # A nonstationary bass body gives one distinguishable reference rather than
    # a periodic constant sine correlation peak.
    pulse=.25*np.sin(2*np.pi*(62*t+720*t*t))*np.exp(-t/.023)
    i=round(when*sr);audio[i:i+len(pulse)]=pulse[:,None]
    edge={'set_start_frame':0,'set_end_frame':len(audio),'blended_front_audit':{'checks':[
        {'role':'tail:native_estimate_mixture','witness_only':True,'recognized':[
            {'seconds':when,'delay_seconds':0.,'raw_mixture_identity_confirmed':True}]}]}}
    proof=_master_native_estimate_witnesses(audio,audio*.8,sr,edge,0,.003)
    assert proof[0]['frame']==round(when*sr) and proof[0]['additional_delay_seconds']==0
    with pytest.raises(ValueError,match='historical bass witness'):
        _master_native_estimate_witnesses(audio,np.roll(audio,48,axis=0),sr,edge,0,.003)
