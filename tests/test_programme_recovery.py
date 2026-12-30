"""Metadata-only recovery regressions: no quality gate is mocked away in production."""
from copy import deepcopy
from types import SimpleNamespace
import json

import pytest

from superdj import programme
from superdj.planner import RouteInfeasible, plan_tracks
from superdj.render_index import RenderIndexServiceError, RenderSearchBudgetExceeded
from superdj.storage_budget import StorageLimitError
from superdj.transition_quality import TransitionFailure


def rows(tmp_path, ids):
    result=[]
    for k in ids:
        path=tmp_path/f'recording-{k}.flac';path.write_text(k)
        result.append({'id':k,'path':str(path),'duration':330.,'bpm':120.,'key':'8A',
                       'intensity':.5,'source_sha256':k*64})
    return result


def run_args(tmp_path, **options):
    return SimpleNamespace(**{'work':str(tmp_path/'work'),'sample_rate':48000,'mode':'auto','first':None,
        'last':None,'transition_overrides':None,'fixed_order':None,'grid_json':None,'sync_max_change':.4,
        'tempo_ramp_max_change':None,'max_tempo_change':.06,'allow_repeats':False,**options})


def playlist(records, request, primary=None):
    tracks=[{'id':r['id'],'path':r['path']} for r in records]
    value={'tracks':tracks}
    if primary is not None:
        value['programme']={**request.as_dict(),'automatic_selection':True,'allow_repeats':False,
             'primary_ids':list(primary),'reserve_ids':[r['id'] for r in records if r['id'] not in primary]}
    return value


def fake_plan(args, records, *, route):
    stock={k:v for k,v in route.items() if k not in ('anchor_plan','retention')}
    plan=plan_tracks(records, harmonic_mode='mood',max_tempo_change=args.max_tempo_change,**stock)
    plan['style']='zhilin';plan['mixing_preferences']={'duration_budget_basis':'chapter interval'}
    plan['sections']={k:{'start':0.,'end':240.,'predicted_chapter_seconds':210.}for k in plan['order']}
    for edge in plan['edges']:edge['overlap_bars']=16
    return plan


def complete(plan, records, *, chapter_seconds=None):
    rate=48000;times=chapter_seconds or [210.]*len(plan['order']);starts=[0]
    for t in times:starts.append(starts[-1]+round(t*rate))
    return {'plan':plan,'selection_and_analysis':records,'exports':{'flac':{'full_decode_ok':True}},
            'render':{'assembly_verification':{'verified':True},'sample_rate':rate,'total_frames':starts[-1],
                      'duration_seconds':starts[-1]/rate,'tracks':[{'id':k,'set_start_frame':starts[i]}for i,k in enumerate(plan['order'])]}}


@pytest.fixture(autouse=True)
def fixed_history(monkeypatch):
    monkeypatch.setattr(programme,'assert_new_sources',lambda records:None)


def test_finite_failure_reroutes_same_material_and_reuses_preparation(tmp_path):
    records=rows(tmp_path,'abcde');request=programme.ProgrammeRequest(1050)
    args=run_args(tmp_path);calls=[];prepared=[]
    def prepare(material):
        prepared.extend(r['id']for r in material);return {r['id']:{}for r in material}
    def render(args,records,plan,**options):
        calls.append((args.work,tuple(plan['order'])))
        if len(calls)==1:
            a,b=calls[0][1][1:3];raise TransitionFailure(a,b,'actual combined attacks finite refusal',{'failed_track':b})
        return complete(plan,records)
    report=tmp_path/'report.json'
    value=programme.recover_programme(args,records,playlist(records,request),request,planner=fake_plan,
        renderer=render,prepare=prepare,report_path=report)
    assert len(calls)==2 and len({w for w,o in calls})==2
    assert tuple(calls[0][1][1:3]) not in tuple(zip(calls[1][1],calls[1][1][1:]))
    assert set(value['plan']['order'])==set('abcde') and value['render']['duration_seconds']==1050
    assert len(prepared)==5 and len(set(prepared))==5
    result=json.loads(report.read_text(encoding='utf-8'));assert len(result['refused_contexts'])==1
    assert result['status']=='verified' and result['actual']['normal_count']==5


def test_reserve_replaces_only_the_optional_context_and_keeps_user_locks(tmp_path):
    records=rows(tmp_path,'abcde');request=programme.ProgrammeRequest(840,reserve_count=1)
    locks=tmp_path/'locks.json';locks.write_text(json.dumps([{'from':'a','to':'b'}]))
    args=run_args(tmp_path,first='a',last='d',transition_overrides=str(locks));calls=[];prepared=[]
    def planner(args,records,*,route):
        if set(r['id']for r in records)==set('abcd') and route['forbidden_edges']:
            raise RouteInfeasible('no compatible distinct exact route in current pool')
        return fake_plan(args,records,route=route)
    def prepare(material):
        prepared.extend(r['id']for r in material);return {r['id']:{}for r in material}
    def render(args,records,plan,**options):
        calls.append(plan['order'])
        if len(calls)==1:raise TransitionFailure('b','c','finite stretched attacks',{'failed_track':'c'})
        return complete(plan,records)
    value=programme.recover_programme(args,records,playlist(records,request,'abcd'),request,planner=planner,
        renderer=render,prepare=prepare)
    assert calls==[list('abcd'),list('abed')]
    assert value['render']['duration_seconds']==840 and prepared==list('abcde')
    assert value['plan']['programme_request']['required_edges']==[['a','b']]


def test_local_debt_changes_route_without_marking_musical_refusal(tmp_path):
    records=rows(tmp_path,'abcd');request=programme.ProgrammeRequest(840);calls=[]
    def renderer(args,records,plan,**options):
        calls.append(plan['order'])
        if len(calls)==1:raise RenderSearchBudgetExceeded({'kind':'local','source_ids':plan['order'][1:3]})
        return complete(plan,records)
    report=tmp_path/'report.json'
    programme.recover_programme(run_args(tmp_path),records,playlist(records,request),request,planner=fake_plan,
         renderer=renderer,prepare=lambda material:{r['id']:{}for r in material},report_path=report)
    result=json.loads(report.read_text(encoding='utf-8'))
    assert len(calls)==2 and not result['refused_contexts'] and not result['refused_programmes']
    assert any(e['stage']=='local_budget_context_exhausted' and e['musical_refusal'] is False for e in result['events'])


@pytest.mark.parametrize('error',[RenderIndexServiceError({'reason':'accepted artifact missing'}),StorageLimitError('storage denied')])
def test_service_failure_never_changes_selection(tmp_path,error):
    records=rows(tmp_path,'abcd');request=programme.ProgrammeRequest(840);calls=[]
    def renderer(args,records,plan,**options):calls.append(plan['order']);raise error
    report=tmp_path/'report.json'
    with pytest.raises(type(error)):
        programme.recover_programme(run_args(tmp_path),records,playlist(records,request),request,planner=fake_plan,
            renderer=renderer,prepare=lambda material:{r['id']:{}for r in material},report_path=report)
    result=json.loads(report.read_text(encoding='utf-8'))
    assert len(calls)==1 and result['status']=='service_failure'
    assert not result['refused_contexts'] and not result['refused_programmes']


def test_explicit_fixed_order_finite_refusal_is_not_silently_edited(tmp_path):
    records=rows(tmp_path,'abcd');request=programme.ProgrammeRequest(840);calls=[]
    def renderer(args,records,plan,**options):calls.append(plan['order']);raise TransitionFailure('b','c','finite')
    with pytest.raises(programme.ProgrammeExhausted):
        programme.recover_programme(run_args(tmp_path,mode='fixed'),records,playlist(records,request),request,
            planner=fake_plan,renderer=renderer,prepare=lambda material:{r['id']:{}for r in material})
    assert calls==[list('abcd')]


def test_strict_actual_duration_and_exception_quota(tmp_path):
    records=rows(tmp_path,'abcde');args=run_args(tmp_path);request=programme.ProgrammeRequest(1050,max_exceptions=0)
    route=programme._route_controls(args,programme._Proposal(tuple('abcde')),[])
    plan=fake_plan(args,records,route=route);plan['programme_request']=request.as_dict()
    assert programme.require_predicted(plan,records,request.as_dict())['passed']
    plan['sections'][plan['order'][0]]['chapter_duration_exception_reason']='real structural short chapter'
    with pytest.raises(programme.ProgrammePacingError):
        programme.require_actual(plan,records,complete(plan,records,chapter_seconds=[175,210,210,210,240])['render'])
    short=deepcopy(plan);short['programme_request']=programme.ProgrammeRequest(1200).as_dict()
    with pytest.raises(programme.ProgrammePacingError):
        programme.require_actual(short,records,complete(short,records,chapter_seconds=[200]*5)['render'])


def test_multiple_short_chapters_expand_and_replan_together(tmp_path):
    records=rows(tmp_path,'abcdef');extra=rows(tmp_path,'g');request=programme.ProgrammeRequest(1050,reserve_count=1,max_exceptions=0)
    calls=[];expanded=[]
    def planner(args,material,*,route):
        result=fake_plan(args,material,route=route)
        calls.append(set(result['order']))
        for key in ('a','b'):
            if key in result['sections']:
                result['sections'][key]['predicted_chapter_seconds']=150.
        return result
    def grow(existing):
        expanded.append(len(existing))
        return extra if len(existing)==6 else []
    result=programme.recover_programme(run_args(tmp_path),records,playlist(records,request,'abcde'),request,
        planner=planner,renderer=lambda args,material,plan,**options:complete(plan,material),
        prepare=lambda material:{r['id']:{}for r in material},grow=grow)
    assert expanded==[6] and calls==[set('abcde'),set('cdefg')]
    assert result['render']['duration_seconds']==1050


def test_complete_pool_proven_geometry_shortage_skips_audio_and_repeated_routes(tmp_path,monkeypatch):
    from superdj import programme_capacity
    records=rows(tmp_path,'abcde');request=programme.ProgrammeRequest(1050,max_exceptions=0)
    calls=[]
    def planner(args,material,*,route):
        result=fake_plan(args,material,route=route);calls.append(result['order'])
        for section in result['sections'].values():section['predicted_chapter_seconds']=150.
        return result
    def proof(material,profiles,settings,**options):
        assert options['pool_complete'] and options['expected_pool_size']==len(records)
        return programme_capacity.CapacityReport(True,True,'complete relaxed geometry',
            maximum_normal_slots=3,maximum_track_count=3,maximum_seconds=790.,shortfall_seconds=155.,
            requested_minimum_seconds=945.,source_count=5)
    monkeypatch.setattr(programme_capacity,'assess_capacity',proof)
    def no_audio(*args,**kwargs):pytest.fail('An impossible source pool must not enter audio rendering')
    with pytest.raises(programme.ProgrammeCapacityExhausted) as error:
        programme.recover_programme(run_args(tmp_path),records,playlist(records,request,'abcde'),request,
            planner=planner,renderer=no_audio,prepare=no_audio,report_path=tmp_path/'report.json')
    assert len(calls)==1 and error.value.report['capacity']['shortfall_seconds']==155.
    assert error.value.report['status']=='capacity_exhausted'
    with pytest.raises(programme.ProgrammeCapacityExhausted) as resumed:
        programme.recover_programme(run_args(tmp_path),records,playlist(records,request,'abcde'),request,
            planner=no_audio,renderer=no_audio,prepare=no_audio,report_path=tmp_path/'report.json')
    assert resumed.value.report['events'][0]['reused_exact_proof'] is True


def test_pool_only_probes_enough_and_expands_small_distinct_batch(tmp_path):
    originals=rows(tmp_path,'abcdefg');request=programme.ProgrammeRequest(630,reserve_count=1);calls=[]
    def probe(path):calls.append(path);return 330,48000
    files=[r['path'] for r in originals]
    selected=programme.select_pool(files,request,allow_repeats=True,probe=probe,fingerprint=lambda path:path.stem)
    assert len(calls)==4 and len(selected['tracks'])==4 and len(selected['programme']['remaining_paths'])==3
    initial=[{**track,'source_sha256':__import__('pathlib').Path(track['path']).stem}for track in selected['tracks']]
    grown=programme.expand_reserve_batch(selected,initial,request,probe=probe,fingerprint=lambda path:path.stem)
    assert len(calls)==5 and len(grown)==1 and grown[0]['id']=='track_05'
    assert len(selected['programme']['remaining_paths'])==2


def test_next_reserve_batch_is_analyzed_only_after_distinct_current_routes_exhaust(tmp_path):
    initial=rows(tmp_path,'abcd');extra=rows(tmp_path,'e');request=programme.ProgrammeRequest(840,reserve_count=1)
    options=playlist(initial,request,'abcd');calls=[];expanded=[]
    def planner(args,records,*,route):
        if set(r['id']for r in records)==set('abcd') and route['forbidden_edges']:
            raise RouteInfeasible('no compatible distinct route')
        return fake_plan(args,records,route=route)
    def renderer(args,records,plan,**options):
        calls.append(plan['order'])
        if len(calls)==1:raise TransitionFailure('b','c','finite stretched attacks',{'failed_track':'c'})
        return complete(plan,records)
    def grow(existing):
        expanded.append([r['id'] for r in existing]);return extra if len(expanded)==1 else []
    result=programme.recover_programme(run_args(tmp_path,first='a',last='d'),initial,options,request,planner=planner,
        renderer=renderer,prepare=lambda material:{r['id']:{}for r in material},grow=grow)
    assert expanded==[list('abcd')] and result['render']['duration_seconds']==840
    assert 'e' in result['plan']['order'] and len(calls)==2


def test_typed_geometry_failure_targets_relevant_source_without_audio(tmp_path):
    from superdj.compact import CompactRouteRefusal
    pool=rows(tmp_path,'abcde');request=programme.ProgrammeRequest(840,reserve_count=1);calls=[]
    def planner(args,records,*,route):
        if 'c'in {r['id']for r in records}:
            error=CompactRouteRefusal('native grid has no compatible window',('c',));error.proposed_order=tuple('abcd');raise error
        return fake_plan(args,records,route=route)
    def renderer(args,records,plan,**options):calls.append(plan['order']);return complete(plan,records)
    result=programme.recover_programme(run_args(tmp_path),pool,playlist(pool,request,'abcd'),request,planner=planner,
        renderer=renderer,prepare=lambda material:{r['id']:{}for r in material})
    assert len(calls)==1 and set(result['plan']['order'])==set('abde')


def test_stock_structural_refusal_replaces_optional_source_before_other_routes(tmp_path):
    from superdj.compact import CompactRouteRefusal
    pool=rows(tmp_path,'abcde');request=programme.ProgrammeRequest(840,reserve_count=1);calls=[]
    report=tmp_path/'report.json'
    def planner(args,records,*,route):
        ids={r['id']for r in records};calls.append(ids)
        if 'c' in ids:
            error=CompactRouteRefusal('b → c: no supported common SYNC window',('c',),pair=('b','c'),unsupported_auto_sources=('c',))
            error.proposed_order=tuple('abcd');raise error
        return fake_plan(args,records,route=route)
    result=programme.recover_programme(run_args(tmp_path),pool,playlist(pool,request,'abcd'),request,planner=planner,
        renderer=lambda args,records,plan,**_:complete(plan,records),prepare=lambda material:{r['id']:{}for r in material},report_path=report)
    assert calls==[set('abcd'),set('abde')]
    assert set(result['plan']['order'])==set('abde')
    ledger=json.loads(report.read_text(encoding='utf8'))
    assert ledger['structurally_unsupported_ids']==['c'] and len(ledger['structural_contexts'])==1
    # Same engine/source/grid context on resume does not repeat the refusal.
    calls.clear()
    programme.recover_programme(run_args(tmp_path),pool,playlist(pool,request,'abcd'),request,planner=planner,
        renderer=lambda args,records,plan,**_:complete(plan,records),prepare=lambda material:{r['id']:{}for r in material},report_path=report)
    assert calls==[set('abde')]


def test_adaptive_chapter_target_can_recover_with_automatic_count_change(tmp_path):
    pool=rows(tmp_path,'abcdefgh');request=programme.ProgrammeRequest(1680,max_exceptions=0);calls=[]
    def planner(args,material,*,route):
        result=fake_plan(args,material,route=route)
        target=getattr(args,'track_play_seconds',None) or 210.;calls.append((len(material),target))
        for key in result['order']:
            result['sections'][key]['predicted_chapter_seconds']=150. if len(material)==8 and key=='a' else target
        return result
    result=programme.recover_programme(run_args(tmp_path),pool,playlist(pool,request,'abcdefgh'),request,planner=planner,
        renderer=lambda args,material,plan,**_:complete(plan,material,chapter_seconds=[240.]*len(material)),
        prepare=lambda material:{r['id']:{}for r in material})
    assert calls[0]==(8,210.) and calls[-1]==(7,240.)
    assert result['render']['duration_seconds']==1680 and 'a' not in result['plan']['order']


def test_direct_native_source_window_error_retains_exact_pair_and_role(tmp_path):
    from superdj.recovery import render_with_recovery
    from superdj.render import SourceWindowError
    material=rows(tmp_path,'abc');args=run_args(tmp_path)
    plan=fake_plan(args,material,route=programme._route_controls(args,programme._Proposal(tuple('abc'),tuple('abc')),[]))
    def render(*args,**kwargs):raise SourceWindowError('b',['tail'],'native failures',{'test':'evidence'})
    with pytest.raises(TransitionFailure) as exc:
        render_with_recovery(plan,material,{},tmp_path/'out.wav',tmp_path/'render',renderer=render,maximum_attempts=1)
    assert (exc.value.outgoing,exc.value.incoming)==('b','c')
    assert exc.value.evidence=={'failed_track':'b','failed_roles':['tail'],'test':'evidence'}
    assert exc.value.failed_candidate_plan['order']==list('abc')


def test_make_surface_forwards_explicit_opt_in(monkeypatch,tmp_path):
    from superdj import cli,make
    values=[];monkeypatch.setattr(make,'make',lambda args:values.append(args) or 'make')
    result=cli.main(['make',str(tmp_path),'--duration-seconds','7200','--reserve-count','6','--max-chapter-exceptions','4','--style','zhilin','--harmonic-mode','mood'])
    assert result=='make' and len(values)==1
    request=programme.request_from_args(values[0]);assert request.target_count==34 and request.reserves==6 and request.max_exceptions==4


def test_exhausted_opening_matches_only_its_original_three_decks(tmp_path):
    records=rows(tmp_path, 'abcde')
    plan=fake_plan(run_args(tmp_path), records, route={})
    a,b,c,d,e=plan['order']
    journal={'status':'failed','attempts':[
        {'attempt':1,'from':b,'to':c,'selection':{'changed_track':b,'boundary':'end',
                                                 'new_section':[0.,232.]}},
        {'attempt':2,'from':a,'to':b}]}
    assert programme._exhausted_opening(plan,journal,(a,b))
    key=programme._physical(plan,records,48000,(a,b))
    changed=deepcopy(plan)
    changed['order']=[a,b,c,e,d]
    changed['edges']=[{'from':x,'to':y,'overlap_bars':16} for x,y in zip(changed['order'],changed['order'][1:])]
    assert programme._physical(changed,records,48000,(a,b))==key
    changed['sections'][c]['start']+=1/48000
    assert programme._physical(changed,records,48000,(a,b))!=key
    assert not programme._exhausted_opening(plan,dict(journal,status='searching'),(a,b))
    journal['attempts'][0]['selection']['changed_track']=c
    assert not programme._exhausted_opening(plan,journal,(a,b))


def test_two_refused_openings_try_a_third_candidate_but_keep_local_fallback(tmp_path):
    records=rows(tmp_path, 'abcde')
    plan=fake_plan(run_args(tmp_path),records,route={})
    order=tuple(plan['order'])
    a,b,c=order[:3]
    proposal=programme._Proposal(order,avoid=((c,b),))
    choices=programme._proposals_after(proposal,plan,records,{r['id']:r for r in records},
        set(order),(),{'fixed_order':None,'automatic_selection':False},failure_pair=(a,b))
    assert choices[0].avoid==((c,b),(a,b))
    assert any(option.avoid==((a,b),) for option in choices)


def test_chapter_floor_and_automatic_share_survive_a_metadata_refusal(tmp_path):
    material=rows(tmp_path,'abcdef')
    request=programme.ProgrammeRequest(1050)
    manifest=playlist(material,request,'abcde')
    manifest['programme']['primary_source_share']={'percent':80,'main_ids':list('abcd')}
    log=tmp_path/'report.json'
    calls=[]
    def planner(args,records,*,route):
        assert args._programme_chapter_floor==119.95
        plan=fake_plan(args,records,route=route)
        calls.append(plan['order'])
        if 'e' in plan['order']:
            plan['sections']['e']['predicted_chapter_seconds']=119.4
        return plan
    def prepare(records):
        assert 'e' not in {r['id'] for r in records}
        return {r['id']:{} for r in records}
    for _ in range(2):
        calls.clear()
        result=programme.recover_programme(run_args(tmp_path),material,manifest,request,
                  planner=planner,renderer=lambda args,records,plan,**_:complete(plan,records),
                  prepare=prepare,report_path=log)
        assert len(calls)==2 and set(result['plan']['order'])==set('abcdf')
        ledger=json.loads(log.read_text(encoding='utf8'))
        bad=next(x for x in ledger['events'] if x['stage']=='metadata_refusal')
        assert bad['order']==calls[0] and bad['outside_limits']==['e']
        assert ledger['pacing_refusals_by_source']=={'e'*64:1}
