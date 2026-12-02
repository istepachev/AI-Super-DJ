from copy import deepcopy
from pathlib import Path
import pytest
from superdj.execution import execution,cached,key_for
from superdj.render_index import enable
from superdj.clip_reuse import rebind_clip_context,legacy_dependencies,semantic_dependencies


def dependencies(path):
    return {'record':{'id':'b','path':str(path)},'head':{'times':[1.,1.5,2.]},
        'section':{'start':1.,'end':10.,'locked_start':False,'locked_end':False},
        'previous':{'from':'a','to':'b','mode':'beatmapped_bass_swap','tempo_technique':'shared_phase_sync',
            'shared_clock':{'frames':[0,4000,8000]},'overlap_frames':8000,
            'outgoing_native_clock':{'times':[8.,8.5,9.],'boundary_locked':False},
            'outgoing_source_end':9.,'incoming_source_start':1.}}


def test_changed_other_deck_metadata_reuses_checked_pcm_without_new_producer(tmp_path):
    source=tmp_path/'source';source.write_bytes(b'input');calls=[]
    with execution() as session:
        index=enable(session,'programme')
        before=dependencies(source);after=deepcopy(before)
        after['previous']['outgoing_native_clock']['boundary_locked']=True
        after['previous']['outgoing_source_end']=9.02
        def produce():
            calls.append(1);path=session.work/'passing';path.write_bytes(b'passed PCM')
            return {'path':str(path),'previous_transition':{},'next_transition':{}}
        first=cached('clip',before,produce,session.work)
        key=lambda deps:key_for({'engine':index._stage_engine('clip'),'stage':'clip','dependencies':legacy_dependencies(deps)})
        budget=deepcopy(index._read('budget'));count=index.metrics['fresh_candidates']
        proof=rebind_clip_context(index,before,after,old_key=key(before),new_key=key(after),proof_path=tmp_path/'proof.json')
        assert proof['applied'] and not proof['audio_recomputed']
        assert cached('clip',after,lambda:pytest.fail('An identical own source was rendered again'),session.work)==first
        assert calls==[1] and index.metrics['fresh_candidates']==count and index._read('budget')==budget


@pytest.mark.parametrize('change',['own_lock','own_window','shared_clock','unknown'])
def test_meaningful_own_processing_changes_never_alias(tmp_path,change):
    source=tmp_path/'source';source.write_bytes(b'input')
    before=dependencies(source);after=deepcopy(before)
    if change=='own_lock':after['section']['locked_start']=True
    if change=='own_window':after['head']['times'][0]=1.01
    if change=='shared_clock':after['previous']['shared_clock']['frames'][1]+=1
    if change=='unknown':after['previous']['future_processing_control']=True
    assert key_for(semantic_dependencies(before))!=key_for(semantic_dependencies(after))


def test_corrupt_old_artifact_cannot_be_rebound(tmp_path):
    source=tmp_path/'source';source.write_bytes(b'input')
    with execution() as session:
        index=enable(session,'programme');before=dependencies(source);after=deepcopy(before)
        after['previous']['outgoing_source_end']=9.02
        output=session.work/'wave';output.write_bytes(b'passed')
        cached('clip',before,lambda:{'path':str(output)},session.work)
        key=lambda deps:key_for({'engine':index._stage_engine('clip'),'stage':'clip','dependencies':legacy_dependencies(deps)})
        output.write_bytes(b'corrupt')
        with pytest.raises(ValueError,match='missing or corrupt'):
            rebind_clip_context(index,before,after,old_key=key(before),new_key=key(after),proof_path=tmp_path/'proof.json')
        assert index._read(key(after))is None
