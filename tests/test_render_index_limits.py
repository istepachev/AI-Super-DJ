from pathlib import Path
from copy import deepcopy
import pytest
from superdj.execution import execution,cached,sha256
from superdj.render_index import enable,RenderSearchBudgetExceeded,RenderIndexServiceError,clip_dependencies
from superdj.render_index import indexed_compensate
from superdj.render import SourceWindowError
from superdj.transition_quality import TransitionFailure
from test_render_index import deps


def test_recovery_clock_survives_restart_and_stops_only_additional_dsp(tmp_path,monkeypatch):
    clock=[0.];monkeypatch.setattr('superdj.render_index.time.monotonic',lambda:clock[0])
    path=tmp_path/'a';path.write_bytes(b'a')
    for i,cost in enumerate((.1,2.)):
        with execution(tmp_path/'cache')as session:
            enable(session,'clock',max_group_candidates=10,recovery_seconds=1.)
            def work():clock[0]+=cost;return {'verified':True}
            cached('clip',deps(path,start=float(i)),work,session.work)
    with execution(tmp_path/'cache')as session:
        enable(session,'clock',max_group_candidates=10,recovery_seconds=1.)
        with pytest.raises(RenderSearchBudgetExceeded):
            cached('clip',deps(path,start=2.),lambda:pytest.fail('Time-exhausted DSP must not run'),session.work)


def test_programme_extra_budget_preserves_first_attempt_for_other_sources(tmp_path):
    paths=[]
    for name in 'abc':
        p=tmp_path/name;p.write_bytes(name.encode());paths.append(p)
    with execution(tmp_path/'cache')as session:
        enable(session,'programme',max_extra_candidates=1)
        for i in (0,1):cached('clip',deps(paths[i],identity=str(i)),lambda:{'ok':True},session.work)
        cached('clip',deps(paths[0],identity='0',start=1.),lambda:{'ok':True},session.work)
        with pytest.raises(RenderSearchBudgetExceeded):
            cached('clip',deps(paths[1],identity='1',start=1.),lambda:pytest.fail('Extra budget must be shared'),session.work)
        assert cached('clip',deps(paths[2],identity='2'),lambda:{'ok':True},session.work)['ok']


def test_temporary_index_keeps_failures_bounded_without_persistent_storage(tmp_path):
    path=tmp_path/'source';path.write_bytes(b'source')
    with execution()as session:
        root=session.root;index=enable(session,'small RAM',max_group_candidates=2)
        index.memory_limit=1024
        calls=[]
        def fail():
            calls.append(1)
            raise SourceWindowError('a',['head'],'unrecognized',{'large':'x'*2048})
        for i in range(3):
            with pytest.raises(SourceWindowError)as error:cached('clip',deps(path),fail,session.work)
            assert bool(error.value.evidence.get('render_index_replayed_rejection'))==bool(i)
        assert calls==[1]
        # A distinct native window consumes the remaining local allowance;
        # repeated failure evidence cannot displace the prior rejection/debt.
        with pytest.raises(SourceWindowError):cached('clip',deps(path,start=1.),fail,session.work)
        assert index.memory_bytes<=1024
        with pytest.raises(RenderSearchBudgetExceeded)as budget:
            cached('clip',deps(path,start=2.),lambda:pytest.fail('Eviction must not reset the attempt budget'),session.work)
        assert budget.value.info['kind']=='local'
        for start in range(2):
            with pytest.raises(SourceWindowError):
                cached('clip',deps(path,start=float(start)),lambda:pytest.fail('Exact rejection must be retained'),session.work)
        assert calls==[1,1]
    assert not root.exists()


def test_backend_corrections_are_bounded_without_accepting_an_unverified_render(tmp_path):
    path=tmp_path/'source';path.write_bytes(b'source');calls=[]
    def correction():calls.append(1)
    with execution()as session:
        enable(session,'corrections',max_backend_corrections=2)
        def produce():
            indexed_compensate(correction);indexed_compensate(correction)
            with pytest.raises(ValueError,match='budget exhausted'):indexed_compensate(correction)
            raise SourceWindowError('a',['head'],'actual audit still refuses',{'verified':False})
        with pytest.raises(SourceWindowError,match='actual audit still refuses'):
            cached('clip',deps(path),produce,session.work)
    assert len(calls)==2


@pytest.mark.parametrize('outcomes',[(False,False),(False,True),(True,False)])
def test_rejected_map_proposals_do_not_consume_the_stretch_budget(tmp_path,outcomes):
    path=tmp_path/'source';path.write_bytes(b'source');calls=[]
    def correction(passed):
        calls.append(passed)
        if not passed:raise ValueError('backend rejected the proposed map')
        return 'measured candidate'
    with execution()as session:
        enable(session,'failed corrections',max_backend_corrections=2)
        def produce():
            for passed in outcomes:
                if passed:assert indexed_compensate(correction,True)=='measured candidate'
                else:
                    with pytest.raises(ValueError,match='backend rejected'):
                        indexed_compensate(correction,False)
            for _ in range(2-sum(outcomes)):
                assert indexed_compensate(correction,True)=='measured candidate'
            with pytest.raises(ValueError,match='budget exhausted'):
                indexed_compensate(correction,True)
            raise SourceWindowError('a',['head'],'actual audit still refuses',{'verified':False})
        with pytest.raises(SourceWindowError,match='actual audit still refuses'):
            cached('clip',deps(path),produce,session.work)
    assert calls==[*outcomes,*([True]*(2-sum(outcomes)))]
    # Leaving the failed indexed producer must restore the ordinary API context.
    assert indexed_compensate(correction,True)=='measured candidate'
    assert calls==[*outcomes,*([True]*(3-sum(outcomes)))]


def test_changed_neighbour_does_not_exhaust_a_working_deck_but_shares_extra_budget(tmp_path):
    path=tmp_path/'source';path.write_bytes(b'source');calls=[]
    def item(clock):
        value=deps(path);value['next']={'from':'a','to':'b','target_bpm':clock};return value
    def produce():calls.append(1);return {'verified':True}
    for identity,clock in [('old neighbour',120.),('new neighbour',121.)]:
        with execution(tmp_path/'cache')as session:
            enable(session,'neighbours',max_group_candidates=1,max_extra_candidates=1,
                source_identities={'b':identity})
            assert cached('clip',item(clock),produce,session.work)['verified']
    assert len(calls)==2

    with execution(tmp_path/'cache')as session:
        enable(session,'neighbours',max_group_candidates=1,max_extra_candidates=1,
            source_identities={'b':'new neighbour'})
        with pytest.raises(RenderSearchBudgetExceeded):
            cached('clip',item(122.),lambda:pytest.fail('Same-neighbour search stays bounded'),session.work)
    with execution(tmp_path/'cache')as session:
        enable(session,'neighbours',max_group_candidates=1,max_extra_candidates=1,
            source_identities={'b':'third neighbour'})
        with pytest.raises(RenderSearchBudgetExceeded):
            cached('clip',item(123.),lambda:pytest.fail('Changing neighbours cannot bypass the programme budget'),session.work)
    assert len(calls)==2


@pytest.mark.parametrize('side',['previous','next'])
def test_changed_neighbour_window_has_its_own_budget_but_own_window_does_not(tmp_path,side):
    path=tmp_path/'source';path.write_bytes(b'source');calls=[]
    def item(other_start,own_start=0.):
        value=deps(path,start=own_start)
        other_side='outgoing'if side=='previous'else'incoming'
        own_side='incoming'if side=='previous'else'outgoing'
        value[side]={'from':'b'if side=='previous'else'a','to':'a'if side=='previous'else'b',
            other_side+'_source_start':other_start,other_side+'_source_end':other_start+30.,
            own_side+'_source_start':own_start,own_side+'_source_end':own_start+30.}
        return value
    def produce():calls.append(1);return {'verified':True}
    for other_start in (10.,20.):
        with execution(tmp_path/'cache')as session:
            enable(session,'window contexts',max_group_candidates=1,max_extra_candidates=1,
                source_identities={'b':'same adjacent recording'})
            assert cached('clip',item(other_start),produce,session.work)['verified']
    with execution(tmp_path/'cache')as session:
        enable(session,'window contexts',max_group_candidates=1,max_extra_candidates=1,
            source_identities={'b':'same adjacent recording'})
        with pytest.raises(RenderSearchBudgetExceeded):
            cached('clip',item(20.,own_start=1.),lambda:pytest.fail('Own cue changes must remain bounded'),session.work)
        with pytest.raises(RenderSearchBudgetExceeded):
            cached('clip',item(30.),lambda:pytest.fail('New adjacent cues must not replenish the shared budget'),session.work)
    assert len(calls)==2


def test_metadata_lru_eviction_during_artifact_check_is_safe(tmp_path,monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    import superdj.execution as module
    with execution()as session:
        index=enable(session,'concurrent LRU');artifact=session.work/'artifact';artifact.write_bytes(b'checked PCM')
        value={'path':str(artifact)};index._remember('a',value)
        entered=threading.Event();release=threading.Event();original=module.sha256
        def digest(path):
            entered.set();assert release.wait(5);return original(path)
        monkeypatch.setattr(module,'sha256',digest)
        with ThreadPoolExecutor(max_workers=1)as pool:
            future=pool.submit(index._memory_result,'a');assert entered.wait(5)
            index.result_limit=1;index._remember('b',0,metadata_only=True)
            assert 'a'not in index.results
            release.set();assert future.result()==value
        assert index.result_bytes==sum(item['bytes']for item in index.results.values())


def _clip_key(index,dependencies):
    from superdj.execution import key_for
    return key_for({'engine':index._stage_engine('clip'),'stage':'clip','dependencies':clip_dependencies(dependencies)})


def test_large_accepted_descriptors_survive_ram_and_source_measurement_pressure(tmp_path):
    paths=[]
    for name in ('a','b'):
        p=tmp_path/name;p.write_bytes(name.encode());paths.append(p)
    with execution()as session:
        index=enable(session,'accepted tier',max_group_candidates=1,max_extra_candidates=0)
        index.result_limit=1000;index.metadata_disk_limit=20000;index.measurement_disk_limit=3000
        results=[]
        for n,path in enumerate(paths):
            audio=session.work/f'clip-{n}';audio.write_bytes(bytes([n]))
            value={'path':str(audio),'audit':{'passed':True,'native_and_blend_witness':'x'*5000}}
            d=deps(path,identity=str(n));assert cached('clip',d,lambda:value,session.work)==value
            results.append((d,value))
        assert index.result_bytes<=index.result_limit
        assert not any(_clip_key(index,d) in index.results for d,_ in results)
        for n in range(8):
            index._remember('measurement-'+str(n),{'metadata':'m'*1600},metadata_only=True,required=False)
        assert session.metrics['counts']['render_index_measurement_evictions']>0
        assert index.measurement_disk_bytes<=index.measurement_disk_limit
        assert index.metadata_bytes==sum(p.stat().st_size for p in index.metadata_files)
        for d,value in results:
            assert cached('clip',d,lambda:pytest.fail('Accepted native QA was discarded'),session.work)==value
        assert index.metrics['fresh_candidates']==2


def test_measurement_ram_hit_refreshes_disk_eviction_order(tmp_path):
    with execution()as session:
        index=enable(session,'measurement recency')
        # A disk quota which fits exactly two of these compact descriptors.
        index.measurement_disk_limit=4500
        for key in ('first','second'):
            index._remember(key,{'metadata':'m'*1400},metadata_only=True,required=False)
        assert index._memory_result('first')=={'metadata':'m'*1400}
        index._remember('third',{'metadata':'m'*1400},metadata_only=True,required=False)
        assert index._temporary_path('result','first').exists()
        assert not index._temporary_path('result','second').exists()
        assert index._temporary_path('result','third').exists()


def test_accepted_witness_loss_replays_native_qa_once_without_spending_musical_debt(tmp_path):
    source=tmp_path/'source';source.write_bytes(b'source');calls=[]
    with execution()as session:
        index=enable(session,'witness restoration',max_group_candidates=1,max_extra_candidates=0)
        witness=session.root/'percussion.wav';audio=session.work/'clip.wav'
        d=deps(source);key=_clip_key(index,d)
        def native():
            calls.append(1)
            witness.write_bytes(b'validated estimate');audio.write_bytes(b'validated clip')
            return {'path':str(audio),'percussion':{'estimate_path':str(witness)},'quality':{'passed':True}}
        original=cached('clip',d,native,session.work)
        witness.unlink()
        assert cached('clip',d,native,session.work)==original
        assert calls==[1,1]
        budget=index._read('budget')
        assert budget['extra_candidates']==0
        assert next(iter(budget['groups'].values()))['attempts']==1
        missing=budget['accepted_metadata_restorations'][key]['invalid_result']['witnesses'][0]
        assert missing['path']==str(witness) and len(missing['expected_sha256'])==64
        witness.write_bytes(b'wrong replacement!')
        with pytest.raises(RenderIndexServiceError)as e:
            cached('clip',d,lambda:pytest.fail('Second service failure is not acoustic work'),session.work)
        assert e.value.info['kind']=='accepted_result_service'
        invalid=e.value.info['invalid_result']['witnesses'][0]
        assert invalid['path']==str(witness) and invalid['actual_sha256']!=invalid['expected_sha256']
        assert calls==[1,1]
        archives=list(index.temporary_root.glob('invalid-*.json'))
        assert len(archives)==1 # identical original descriptor; full original value stays archived


def test_failed_native_revalidation_never_returns_old_accepted_pcm(tmp_path):
    source=tmp_path/'source';source.write_bytes(b'source')
    with execution()as session:
        index=enable(session,'native revalidation')
        audio=session.work/'clip.wav';audio.write_bytes(b'original')
        d=deps(source)
        assert cached('clip',d,lambda:{'path':str(audio)},session.work)
        audio.unlink()
        def refuse():raise SourceWindowError('a',['head'],'fresh native audit failed',{'passed':False})
        with pytest.raises(SourceWindowError):cached('clip',d,refuse,session.work)
        audio.write_bytes(b'original')
        with pytest.raises(SourceWindowError)as e:
            cached('clip',d,lambda:pytest.fail('Fresh rejection must preflight'),session.work)
        assert e.value.evidence['render_index_replayed_rejection']


def test_service_write_refusal_pins_passed_result_in_bounded_ram(tmp_path,monkeypatch):
    from superdj.storage_budget import StorageLimitError
    source=tmp_path/'source';source.write_bytes(b'source')
    with execution()as session:
        index=enable(session,'bounded memory fallback',max_group_candidates=1)
        index.result_limit=2000
        def refuse(*a,**kw):raise StorageLimitError('simulated metadata-only admission refusal')
        monkeypatch.setattr(session.work_budget,'write_metadata_batch',refuse)
        d=deps(source);v={'passed':True,'detail':'a'*1300}
        assert cached('clip',d,lambda:v,session.work)==v
        for n in range(4):
            index._remember('m'+str(n),{'detail':'x'*800},metadata_only=True,required=False)
        assert _clip_key(index,d)in index.memory_only_results
        assert cached('clip',d,lambda:pytest.fail('Do not recompute the passed native render'),session.work)==v
        assert index.result_bytes<=index.result_limit


def test_service_producer_failure_and_programme_limit_are_distinct(tmp_path):
    a=tmp_path/'a';a.write_bytes(b'a')
    b=tmp_path/'b';b.write_bytes(b'b')
    with execution()as session:
        index=enable(session,'budget types',max_group_candidates=2,max_extra_candidates=0)
        def fail():raise OSError('simulated write failure before acoustic verdict')
        for _ in range(2):
            with pytest.raises(OSError):cached('clip',deps(a),fail,session.work)
        assert cached('clip',deps(a),lambda:{'passed':True},session.work)
        with pytest.raises(RenderSearchBudgetExceeded)as error:
            cached('clip',deps(a,start=1.),lambda:pytest.fail('No programme allowance'),session.work)
        assert error.value.info['kind']=='programme'
        assert error.value.info['programme_exhausted'] and not error.value.info['local_exhausted']
        assert cached('clip',deps(b,identity='b'),lambda:{'passed':True},session.work)
        assert index.metrics['service_failures']==2


def test_missing_required_artifact_at_capture_is_service_and_can_be_revalidated(tmp_path):
    a=tmp_path/'a';a.write_bytes(b'a')
    with execution()as session:
        index=enable(session,'missing capture',max_group_candidates=1,max_extra_candidates=0)
        path=session.work/'missing.wav'
        d=deps(a)
        with pytest.raises(RenderIndexServiceError)as error:
            cached('clip',d,lambda:{'path':str(path)},session.work)
        assert error.value.info['path']==str(path)
        assert next(iter(index._read('budget')['groups'].values()))['attempts']==0
        path.write_bytes(b'actual new native QA witness')
        assert cached('clip',d,lambda:{'path':str(path)},session.work)=={'path':str(path)}


def test_direct_sdk_relative_artifact_is_still_content_witnessed(tmp_path,monkeypatch):
    a=tmp_path/'a';a.write_bytes(b'a')
    with execution()as session:
        index=enable(session,'relative artifact')
        with monkeypatch.context()as m:
            m.chdir(session.work)
            path=Path('relative.wav');path.write_bytes(b'approved')
            d=deps(a);v={'clip':{'audio_path':str(path)}}
            assert cached('clip',d,lambda:v,session.work)==v
            path.write_bytes(b'changed!')
            calls=[]
            def revalidate():calls.append(1);path.write_bytes(b'approved');return v
            assert cached('clip',d,revalidate,session.work)==v
            assert calls==[1]


def test_corrupt_spilled_descriptor_is_reported_and_requires_fresh_qa(tmp_path):
    import json
    a=tmp_path/'a';a.write_bytes(b'a')
    with execution()as session:
        index=enable(session,'corrupt descriptor',max_group_candidates=1)
        index.result_limit=100
        d=deps(a);key=_clip_key(index,d)
        value={'passed':True,'audit':'x'*1500}
        assert cached('clip',d,lambda:value,session.work)==value
        stored=index._temporary_path('result',key)
        doc=json.loads(stored.read_text(encoding='utf8'));doc['value']['value']['passed']=False
        stored.write_text(json.dumps(doc),encoding='utf8')
        calls=[]
        def revalidate():calls.append(1);return value
        assert cached('clip',d,revalidate,session.work)==value
        diag=index._read('budget')['accepted_metadata_restorations'][key]['invalid_result']
        assert diag['kind']=='metadata_corrupt'and diag['path']==str(stored)
        assert diag['actual_sha256']!=diag['expected_sha256']and calls==[1]


def test_same_release_restore_retains_full_descriptor_and_native_debt(tmp_path):
    import superdj.render_index as module
    import superdj.execution as engine
    source=tmp_path/'native';source.write_bytes(b'native')
    retained=tmp_path/'retained';retained.mkdir();audio=retained/'accepted.wav';audio.write_bytes(b'approved PCM')
    d=deps(source)
    with execution()as session:
        original=enable(session,'exact release',max_group_candidates=1)
        original.retained_artifact_roots=(retained,)
        accepted=cached('clip',d,lambda:{'path':str(audio),'quality':'native passed'},session.work)
        key=_clip_key(original,d)
        state={'scope':original.scope,'limits':{'candidates':original.limit,'recovery_seconds':original.seconds,
            'extra_candidates':original.extra_limit,'backend_corrections':original.backend_limit},
            'stage_engines':{'clip':original._stage_engine('clip')},'baselines':original.baselines,
            'source_identities':original.source_identities,'metrics':original.metrics,
            'memory':dict(original.memory),'results':{key:original._temporary_read('result',key)}}
    snapshot={'render_index.py':engine.sha256(module.__file__),'execution.py':engine.sha256(engine.__file__)}
    with execution()as session:
        restored=enable(session,'exact release',max_group_candidates=1)
        restored.result_limit=256
        restored.restore_temporary_state(state,source_snapshot=snapshot,
            previous_index_source=module.__file__,retained_roots=(retained,))
        assert cached('clip',d,lambda:pytest.fail('Retained exact release must reuse native QA'),session.work)==accepted
        with pytest.raises(RenderSearchBudgetExceeded)as e:
            cached('clip',deps(source,start=1.),lambda:pytest.fail('Previous local debt was lost'),session.work)
        assert e.value.info['kind']=='local'


def _shared_clip(path,*,other_cue=10.,own_cue=20.,clock=120.,own_map=None,handoff=8,unknown=None):
    value=deps(path);value['head']={'native_map':own_map or [20.,21.],'shared_clock':clock}
    value['previous']={'from':'previous','to':'a','mode':'beatmapped_bass_swap',
        'tempo_technique':'shared_phase_sync','outgoing_source_start':other_cue,
        'outgoing_source_end':other_cue+10.,'incoming_source_start':own_cue,
        'incoming_source_end':own_cue+10.,'overlap_frames':100,'target_bpm':clock,
        'mid_handoff_bars':handoff,'unknown_processing_control':unknown}
    return value


def test_shared_phase_alias_uses_existing_own_deck_proof_only(tmp_path):
    source=tmp_path/'source';source.write_bytes(b'own source');calls=[]
    with execution()as session:
        index=enable(session,'exact own deck proof',max_group_candidates=16)
        def produce():
            path=session.work/f'clip-{len(calls)}';path.write_bytes(b'checked '+bytes([len(calls)]))
            calls.append(1)
            return {'clip':{'audio_path':str(path)},'previous_transition':{},'next_transition':{}}
        base=_shared_clip(source)
        first=cached('clip',base,produce,session.work)
        other_cue=_shared_clip(source,other_cue=12.)
        same_mix=_shared_clip(source,other_cue=14.,handoff=9)
        for d in (other_cue,same_mix,other_cue):
            assert cached('clip',d,lambda:pytest.fail('No own deck inputs changed'),session.work)==first
        assert calls==[1]
        assert session.metrics['counts']['clip_semantic_alias_hits']==3
        # Changed own controls, actual source, timing clock or unknown
        # parameters must all enter a fresh full producer.
        changed=[_shared_clip(source,own_cue=21.),_shared_clip(source,own_map=[20.,21.1]),
                 _shared_clip(source,clock=121.),_shared_clip(source,unknown='must bind')]
        for d in changed:assert cached('clip',d,produce,session.work)!=first
        source.write_bytes(b'changed own source')
        assert cached('clip',base,produce,session.work)!=first
        assert len(calls)==6


def test_shared_phase_exact_refusal_and_transition_updates_win_over_alias(tmp_path):
    source=tmp_path/'source';source.write_bytes(b'source')
    with execution()as session:
        index=enable(session,'alias guards')
        a=_shared_clip(source,other_cue=10.)
        b=_shared_clip(source,other_cue=12.)
        def reject():raise SourceWindowError('a',['head'],'authoritative exact refusal',{'passed':False})
        with pytest.raises(SourceWindowError):cached('clip',a,reject,session.work)
        assert cached('clip',b,lambda:{'verified':True},session.work)
        with pytest.raises(SourceWindowError):
            cached('clip',a,lambda:pytest.fail('Exact rejected context must not be bypassed'),session.work)
    with execution()as session:
        index=enable(session,'updates are not shared')
        a=_shared_clip(source,other_cue=10.)
        b=_shared_clip(source,other_cue=12.)
        first={'verified':True,'previous_transition':{'overlap_frames':90}}
        assert cached('clip',a,lambda:first,session.work)==first
        assert cached('clip',b,lambda:{'verified':True,'previous_transition':{'overlap_frames':91}},session.work)!=first
        assert index.metrics['fresh_candidates']==2


def test_shared_phase_alias_requires_exact_native_artifact_hashes(tmp_path):
    source=tmp_path/'source';source.write_bytes(b'source')
    with execution()as session:
        index=enable(session,'alias witness',max_group_candidates=1)
        a=_shared_clip(source,other_cue=10.)
        b=_shared_clip(source,other_cue=12.)
        audio=session.work/'clip.wav';audio.write_bytes(b'approved')
        first={'clip':{'audio_path':str(audio)}}
        assert cached('clip',a,lambda:first,session.work)==first
        assert cached('clip',b,lambda:pytest.fail('No new deck needed'),session.work)==first
        audio.write_bytes(b'changed!')
        calls=[]
        def native():
            path=session.work/'fresh.wav';path.write_bytes(b'new native QA');calls.append(1)
            return {'clip':{'audio_path':str(path)}}
        assert cached('clip',b,native,session.work)!=first
        assert calls==[1]and index.metrics['accepted_metadata_restorations']==1


def test_finite_automatic_pool_keeps_global_count_for_reporting_and_local_debt(tmp_path):
    source=tmp_path/'source';source.write_bytes(b'source')
    with execution()as session:
        index=enable(session,'automatic owner',track_count=1,max_group_candidates=1,programme_limit_enabled=False)
        def context(n,own=0.):
            value=deps(source,start=own);value['next']={'from':'a','to':f'reserve-{n}','target_bpm':120.}
            return value
        for n in range(19):
            assert cached('clip',context(n),lambda:{'verified':True},session.work)
        state=index._read('budget')
        assert state['extra_candidates']==18>index.extra_limit
        assert index.metrics['programme_limit_enabled']is False
        with pytest.raises(RenderSearchBudgetExceeded)as e:
            cached('clip',context(18,1.),lambda:pytest.fail('Local recovery stays finite'),session.work)
        assert e.value.info['kind']=='local'and not e.value.info['programme_exhausted']
        with pytest.raises(ValueError,match='reporting only'):
            index.continue_programme(1,reason='not needed')


def _overlap_context(outgoing,incoming,variant):
    return {'outgoing':{'source_path':str(outgoing)},'incoming':{'source_path':str(incoming)},
            'transition':{'from':'a','to':'b','mode':'beatmapped_bass_swap','variant':variant}}


def _verified_overlap(path):
    path.write_bytes(b'accepted overlap audio')
    return {'path':str(path),'transition':{'from':'a','to':'b','quality_gate':{'passed':True}}}


def test_accepted_overlaps_release_local_slots_but_failures_and_exact_replays_remain_bounded(tmp_path):
    source_a=tmp_path/'a';source_a.write_bytes(b'a')
    source_b=tmp_path/'b';source_b.write_bytes(b'b')
    def context(variant):return _overlap_context(source_a,source_b,variant)
    with execution(tmp_path/'cache')as session:
        index=enable(session,'one overlap failure slot',max_group_candidates=1,max_extra_candidates=20)
        for variant in range(6):
            assert cached('overlap',context(variant),
                          lambda:_verified_overlap(session.work/f'pass-{variant}.wav'),session.work)
        before=index._read('budget');group=next(iter(before['groups'].values()))
        assert group['attempts']==6
        assert len(group['accepted_overlap_keys'])==6
        assert before['extra_candidates']==5
        def fail():raise TransitionFailure('a','b','wrong rhythm',{'passed':False})
        with pytest.raises(TransitionFailure):cached('overlap',context('failure'),fail,session.work)
    with execution(tmp_path/'cache')as session:
        index=enable(session,'one overlap failure slot',max_group_candidates=1,max_extra_candidates=20)
        retained_budget=index._read('budget')
        assert cached('overlap',context(0),
                      lambda:pytest.fail('An accepted overlap must be reused after restart'),session.work)
        assert index._read('budget')==retained_budget
        with pytest.raises(TransitionFailure)as rejection:
            cached('overlap',context('failure'),lambda:pytest.fail('Exact rejection must be reused'),session.work)
        assert rejection.value.evidence['render_index_replayed_rejection']
        with pytest.raises(RenderSearchBudgetExceeded)as budget:
            cached('overlap',context('another'),lambda:pytest.fail('Failed overlap filled the slot'),session.work)
        assert budget.value.info['local_candidate_slots_used']==1
        assert budget.value.info['accepted_overlap_slots_released']==6


def test_accepted_overlap_credits_do_not_release_shared_work(tmp_path):
    source_a=tmp_path/'a';source_a.write_bytes(b'a')
    source_b=tmp_path/'b';source_b.write_bytes(b'b')
    with execution()as session:
        enable(session,'shared overlap work',max_group_candidates=1,max_extra_candidates=1)
        for variant in range(2):
            assert cached('overlap',_overlap_context(source_a,source_b,variant),
                          lambda:_verified_overlap(session.work/f'{variant}.wav'),session.work)
        with pytest.raises(RenderSearchBudgetExceeded)as refusal:
            cached('overlap',_overlap_context(source_a,source_b,2),
                   lambda:pytest.fail('Successful audio does not replenish shared work'),session.work)
        assert refusal.value.info['kind']=='programme'
        assert refusal.value.info['local_candidate_slots_used']==0


def test_only_failed_overlap_seconds_fill_the_local_time_budget_after_restart(tmp_path,monkeypatch):
    a=tmp_path/'a';a.write_bytes(b'a')
    b=tmp_path/'b';b.write_bytes(b'b')
    clock=[0.]
    monkeypatch.setattr('superdj.render_index.time.monotonic',lambda:clock[0])
    def context(variant):return _overlap_context(a,b,variant)
    with execution(tmp_path/'cache')as session:
        index=enable(session,'successful elapsed overlap work',max_group_candidates=6,recovery_seconds=1.)
        for variant,cost in enumerate((.125,2.,2.)):
            def work():
                clock[0]+=cost
                return _verified_overlap(session.work/f'{variant}.wav')
            assert cached('overlap',context(variant),work,session.work)
        def fail():
            clock[0]+=.625
            raise TransitionFailure('a','b','wrong rhythm',{'passed':False})
        for variant in ('failed first window','failed second window'):
            with pytest.raises(TransitionFailure):cached('overlap',context(variant),fail,session.work)
        state=index._read('budget');group=next(iter(state['groups'].values()))
        assert group['recovery_seconds']==5.25
        assert group['accepted_overlap_recovery_seconds']==4.
        assert state['extra_candidates']==4
    with execution(tmp_path/'cache')as session:
        enable(session,'successful elapsed overlap work',max_group_candidates=6,recovery_seconds=1.)
        with pytest.raises(RenderSearchBudgetExceeded)as refusal:
            cached('overlap',context('fresh window'),lambda:pytest.fail('Pure failure time exhausts local cap'),session.work)
        assert refusal.value.info['kind']=='local'
        assert refusal.value.info['local_candidate_slots_used']==2
        assert refusal.value.info['recovery_seconds']==5.25
        assert refusal.value.info['local_failure_recovery_seconds']==1.25


def test_overlap_slot_stays_reserved_until_acceptance_is_retained(tmp_path,monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import copy_context
    from threading import Event
    a=tmp_path/'a';a.write_bytes(b'a')
    b=tmp_path/'b';b.write_bytes(b'b')
    with execution()as session:
        index=enable(session,'one concurrently settling overlap',max_group_candidates=1)
        arrived=Event();release=Event();original=index._remember
        def delayed(*args,**kwargs):
            arrived.set()
            assert release.wait(5)
            return original(*args,**kwargs)
        monkeypatch.setattr(index,'_remember',delayed)
        with ThreadPoolExecutor(max_workers=1)as worker:
            render=worker.submit(copy_context().run,cached,'overlap',_overlap_context(a,b,'first'),
                                 lambda:_verified_overlap(session.work/'first.wav'),session.work)
            try:
                assert arrived.wait(5)
                with pytest.raises(RenderSearchBudgetExceeded)as refusal:
                    cached('overlap',_overlap_context(a,b,'second'),
                           lambda:pytest.fail('Uncommitted overlap must occupy the slot'),session.work)
                assert refusal.value.info['local_candidate_slots_used']==1
                assert refusal.value.info['accepted_overlap_slots_released']==0
            finally:release.set()
            assert render.result(timeout=5)
        assert cached('overlap',_overlap_context(a,b,'second'),
                      lambda:_verified_overlap(session.work/'second.wav'),session.work)


@pytest.mark.parametrize('successful,previously_credited',[(6,False),(6,True),(5,False)])
def test_restore_legacy_overlaps_and_reconcile_only_proven_successes(tmp_path,successful,previously_credited):
    import superdj.execution as engine
    import superdj.render_index as module
    a=tmp_path/'a';a.write_bytes(b'a')
    b=tmp_path/'b';b.write_bytes(b'b')
    retained=tmp_path/'retained';retained.mkdir()
    sources={'a':sha256(a),'b':sha256(b)}
    with execution()as session:
        index=enable(session,'legacy six',max_group_candidates=6,source_identities=sources)
        index.retained_artifact_roots=(retained,)
        for variant in range(successful):
            cached('overlap',_overlap_context(a,b,variant),
                   lambda:_verified_overlap(retained/f'{variant}.wav'),session.work)
        if successful<6:
            def fail():raise TransitionFailure('a','b','legacy failure',{'passed':False})
            with pytest.raises(TransitionFailure):cached('overlap',_overlap_context(a,b,'legacy failure'),fail,session.work)
        memory=deepcopy(dict(index.memory));budget=memory['budget']
        group=next(iter(budget['groups'].values()))
        exact_keys=group['accepted_overlap_keys']
        if not previously_credited:group.pop('accepted_overlap_keys')
        group.pop('accepted_overlap_recovery_seconds')
        group.update(first_seconds=16.187,recovery_seconds=190.125)
        previous_counters=deepcopy(budget)
        state={'scope':index.scope,'limits':{'candidates':index.limit,'recovery_seconds':index.seconds,
                   'extra_candidates':index.extra_limit,'backend_corrections':index.backend_limit},
               'stage_engines':{'overlap':index._stage_engine('overlap')},'baselines':index.baselines,
               'source_identities':sources,'metrics':index.metrics,'memory':memory,
               'results':{key:index._temporary_read('result',key) for key in exact_keys}}
    snapshot={'render_index.py':sha256(module.__file__),'execution.py':sha256(engine.__file__)}
    new_context=_overlap_context(a,b,'seventh')
    with execution()as session:
        restored=enable(session,'legacy six',max_group_candidates=6,source_identities=sources)
        restored.restore_temporary_state(state,source_snapshot=snapshot,
                                         previous_index_source=module.__file__,retained_roots=(retained,))
        with pytest.raises(RenderSearchBudgetExceeded):
            cached('overlap',new_context,lambda:pytest.fail('Unreconciled old ledger remains conservative'),session.work)
        if not previously_credited:
            damaged=retained/'4.wav';damaged.write_bytes(b'changed original')
            with pytest.raises(ValueError,match='verified audio result'):
                restored.reconcile_accepted_overlap_slots(new_context,exact_keys)
            assert restored._read('budget')==previous_counters
            _verified_overlap(damaged)
        assert restored.reconcile_accepted_overlap_slots(new_context,exact_keys)==(0 if previously_credited else successful)
        assert restored.reconcile_accepted_overlap_slots(new_context,exact_keys)==0
        credited=restored._read('budget');group=next(iter(credited['groups'].values()))
        assert group.pop('accepted_overlap_recovery_seconds',0.)==(190.125 if successful==6 else 0.)
        if not previously_credited:group.pop('accepted_overlap_keys')
        else:group['accepted_overlap_keys']=exact_keys
        assert credited==previous_counters
        if successful==6:
            assert cached('overlap',new_context,lambda:_verified_overlap(session.work/'seventh.wav'),session.work)
        else:
            with pytest.raises(RenderSearchBudgetExceeded)as refusal:
                cached('overlap',new_context,lambda:pytest.fail('Mixed legacy aggregate cannot be safely credited'),session.work)
            assert refusal.value.info['local_candidate_slots_used']==1
            assert refusal.value.info['local_failure_recovery_seconds']==190.125
