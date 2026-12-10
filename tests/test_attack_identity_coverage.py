"""One native front identity, mandatory coverage before timing-map ranking."""
import numpy as np
import pytest
import soundfile as sf

from superdj.attack_candidate import (native_candidate_rank, native_candidate_state,
                                      native_search_action)
from superdj.attack_references import retain_canonical_front_references
from superdj.kick_grid import canonical_deck_front_views, validate_overlap_attacks
from superdj.native_onset_grid import (causal_reference_band, reference_templates,
                                      match_reference_templates)


def point(beat, view, delay=0.):
    t = beat / 2
    return dict(role='tail', beat=beat, view=view, expected_seconds=t,
                observed_seconds=t+delay, grid_output_seconds=t, delay_seconds=delay)


def state(contract, measured, witnesses=None):
    warp = {'source_kick_alignment': {'tail': {'events': [{'beat': i} for i in range(1, 17)],
                'native_mixture_reference': contract,'native_estimate_witnesses':witnesses or {}}}}
    audit = {'measured': measured, 'maximum_measured_drift_seconds': max((abs(p['delay_seconds']) for p in measured), default=None)}
    return native_candidate_state(warp, audit)


def test_complete_native_coverage_ranks_before_smaller_maximum_error():
    contract = {'initial_front_required_beats': [2, 6, 12], 'canonical_primary_required_beats': [2, 6, 12]}
    primary = [point(i, 'primary') for i in range(1, 17)]
    complete_late = state(contract, primary + [point(2, 'initial_front', .005), point(6, 'initial_front'), point(12, 'initial_front')])
    incomplete_fast = state(contract, primary + [point(2, 'initial_front', .001), point(6, 'initial_front')])
    complete_good = state(contract, primary + [point(2, 'initial_front', .002), point(6, 'initial_front'), point(12, 'initial_front')])
    assert complete_late['coverage_complete'] and not complete_late['timing_passed']
    assert incomplete_fast['timing_passed'] and not incomplete_fast['coverage_complete']
    assert incomplete_fast['roles']['tail']['missing_required_views'] == [['tail', 12, 'initial_front']]
    assert native_candidate_rank(complete_good) < native_candidate_rank(complete_late) < native_candidate_rank(incomplete_fast)
    assert native_search_action(incomplete_fast) == 'stop_missing_identity_not_timing'
    assert native_search_action(incomplete_fast, complete_late) == 'restore_complete_coverage_once_and_damp'
    assert native_search_action(incomplete_fast, complete_late, coverage_backtracked=True) == 'stop_unresolved_native_identity'
    assert native_search_action(complete_good) == 'accept_for_final_native_reaudit'


def test_legacy_extra_cannot_replace_the_mandatory_canonical_primary():
    contract = {'canonical_primary_required_beats': [7], 'initial_front_required_beats': [7]}
    measured = [point(i, 'primary') for i in range(1, 12) if i != 7]
    measured += [point(7, 'legacy_primary'), point(7, 'initial_front')]
    result = state(contract, measured)
    assert not result['coverage_complete']
    assert result['roles']['tail']['missing_required_views'] == [['tail', 7, 'primary']]


def body_point(beat,view='native_estimate_mixture',delay=0.):
    p=point(beat,view,delay);p['witness_only']=True;p['canonical_grid_output_seconds']=p['expected_seconds']
    for k in ('expected_seconds','observed_seconds','grid_output_seconds'):p[k]+=.014
    return p


def test_independent_late_body_does_not_authorize_shift_of_on_time_primary():
    p=[point(i,'primary')for i in range(1,10)];w={'required_mixture_beats':[4],'required_estimated_beats':[4]}
    missing=state({},p,w)
    assert not missing['coverage_complete'] and missing['roles']['tail']['recognized_distinct_beats']==9
    late=state({},p+[body_point(4,delay=.008),body_point(4,'native_estimate_estimated')],w)
    assert late['coverage_complete'] and not late['timing_passed']
    assert late['independent_body_timing_conflict_only'] and late['maximum_independent_body_drift_seconds']==.008
    assert native_search_action(late)=='stop_independent_body_timing_conflict_not_primary_delay'
    assert late['roles']['tail']['recognized_distinct_beats']==9 and late['roles']['tail']['recognized_independent_body_witnesses']==2


def test_body_witness_required_but_not_counted_as_primary_coincidence():
    from superdj.transition_quality import reliability
    def clip(identity,role,measure,w=None):
        return {'id':identity,'warp':{'source_kick_alignment':{role:{'events':[],'native_estimate_witnesses':w or {}}},
            'post_render_transient_audit':{'final':{'measured':[{**v,'role':role}for v in measure],
                'unverified':[{'role':role,'beat':i,'reason':'unknown primary'}for i in range(1,34)]}}}}
    primary=[point(i,'primary')for i in range(1,9)];w={'required_mixture_beats':[15]}
    a=clip('a','tail',primary+[body_point(15)],w);b=clip('b','head',primary+[body_point(15)],w)
    edge={'from':'a','to':'b','beats':32,'tempo_technique':'shared_phase_sync'}
    result,=validate_overlap_attacks([a,b],[edge])
    assert result['verified_common_beats']==8
    assert result['independent_native_body_witnesses'][0]['recognized_views']==1
    assert reliability([a,b],edge)['decks'][0]['recognized_beats']==8
    a['warp']['post_render_transient_audit']['final']['measured'].pop()
    with pytest.raises(ValueError,match='native body witnesses remain unverified'):
        validate_overlap_attacks([a,b],[edge])


def fixture(tmp_path):
    sr=8000; stamps=np.arange(1.,6.,.5)
    rng=np.random.default_rng(815)
    audio=np.zeros(sr*7,dtype=np.float32)
    for i,t in enumerate(stamps):
        # A nonperiodic click with a separate delayed bass body.
        pulse=rng.normal(size=72)*np.linspace(1.,.04,72)*.15
        body=.25*np.sin(2*np.pi*71*np.arange(320)/sr)*np.exp(-np.arange(320)/120)
        base=round(t*sr);audio[base:base+72]+=pulse
        audio[base+144:base+464]+=body
    audio=np.column_stack([audio,audio])
    band=causal_reference_band(audio,sr)
    full,indices=reference_templates(band,stamps,'full');short,selected=reference_templates(band,stamps,'initial')
    assert indices == selected == list(range(len(stamps)))
    full_path=tmp_path/'canonical-full.npz';short_path=tmp_path/'canonical-front.npz'
    np.savez(full_path,templates=full);np.savez(short_path,templates=short)
    source={'events':[dict(beat=i+1,source_seconds=float(t),output_seconds=float(t)) for i,t in enumerate(stamps)],
            'canonical_front_attack_templates_path':str(full_path),'canonical_initial_front_attack_templates_path':str(short_path),
            'native_mixture_reference':{'visibility':{},'initial_front_visible_beats':[3], 'initial_front_required_beats':[3]}}
    return sr,stamps,audio,source


def test_native_front_support_is_fixed_from_same_exact_prepared_event(tmp_path):
    sr,stamps,audio,source=fixture(tmp_path)
    retain_canonical_front_references(audio,{'trim_start_seconds':0.},'tail',source,sr)
    contract=source['native_mixture_reference']
    assert 3 in contract['initial_front_required_beats']
    assert len(contract['canonical_primary_required_beats'])>=8
    assert set(contract['canonical_initial_front_required_beats'])<=set(contract['canonical_primary_required_beats'])
    assert set(contract['legacy_initial_front_required_beats'])=={3}
    with np.load(source['canonical_front_attack_templates_path']) as f:templates=f['templates']
    # Exact same causal reference detects an actual 8ms displacement, not the
    # perceived maximum of the independently delayed low body.
    late=np.zeros_like(audio);late[64:]=audio[:-64]
    measured=match_reference_templates(late,sr,list(stamps),templates)
    assert sum(r['eligible'] for r in measured)>=8
    assert all(abs(r['time']-t-.008)<=1/sr for r,t in zip(measured,stamps) if r['eligible'])


def test_full_event_does_not_substitute_for_ambiguous_or_delayed_24ms_front(tmp_path,monkeypatch):
    sr,stamps,audio,source=fixture(tmp_path)
    retain_canonical_front_references(audio,{'trim_start_seconds':0.},'tail',source,sr)
    contract=source['native_mixture_reference']
    beat=contract['canonical_initial_front_required_beats'][0];bad_index=beat-1
    def row(i,t,eligible=True): return dict(index=i,time=float(t),eligible=eligible,template_correlation=.99,alternative_peak_margin=.1)
    full_rows=[row(i,t) for i,t in enumerate(stamps)]
    short_rows=[row(i,t) for i,t in enumerate(stamps)]
    short_rows[bad_index]=row(bad_index,stamps[bad_index]+.008)
    def fake(_,__,___,templates,**kwargs): return full_rows if templates.shape[1]==456 else short_rows
    monkeypatch.setattr('superdj.native_onset_grid.match_reference_templates',fake)
    legacy_primary=[row(i,t) for i,t in enumerate(stamps)]
    legacy_initial=[row(i,t) for i,t in enumerate(stamps)]
    primary,initial,additional=canonical_deck_front_views(audio,sr,stamps,source,legacy_primary,legacy_initial)
    assert primary[bad_index]['eligible'] and not initial[bad_index]['eligible']
    assert 'contradict' in initial[bad_index]['reason']
    assert dict(additional)['canonical_initial_front_conflict'][bad_index]['eligible']
    assert dict(additional)['canonical_initial_front_conflict'][bad_index]['time'] == stamps[bad_index]+.008
    short_rows[bad_index]=row(bad_index,stamps[bad_index],eligible=False)
    primary,initial,additional=canonical_deck_front_views(audio,sr,stamps,source,legacy_primary,legacy_initial)
    assert primary[bad_index]['eligible'] and not initial[bad_index]['eligible']
    assert 'ambiguous' in initial[bad_index]['reason']


def test_canonical_short_template_must_be_exact_native_prefix(tmp_path):
    sr,stamps,audio,source=fixture(tmp_path)
    with np.load(source['canonical_initial_front_attack_templates_path']) as f:templates=f['templates'].copy()
    templates[0,100] += .005
    np.savez(source['canonical_initial_front_attack_templates_path'],templates=templates)
    with pytest.raises(ValueError,match='exact short prefix'):
        retain_canonical_front_references(audio,{'trim_start_seconds':0.},'tail',source,sr)
