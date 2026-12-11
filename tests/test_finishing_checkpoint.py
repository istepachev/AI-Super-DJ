import hashlib,json
from pathlib import Path
import numpy as np
import pytest
import soundfile as sf
from superdj.checkpoints import preserve_completed_render,load_finishing_checkpoint
from superdj.execution import execution


def fixture(work):
    audio=np.random.default_rng(8).normal(0,.03,(16001,2)).astype('float32')
    path=work/'premix.wav';sf.write(path,audio,8000,subtype='FLOAT')
    rendered={'total_frames':len(audio),'sample_rate':8000,'channels':2,
        'assembly_verification':{'verified':True,'frames':len(audio),'pcm_sha256':hashlib.sha256(audio.astype('<f4').tobytes()).hexdigest()}}
    (work/'render.json').write_text(json.dumps(rendered))
    return path,rendered


def test_completed_premix_survives_execution_cleanup_without_audio_copy(tmp_path):
    with execution() as session:
        premix,_=fixture(session.work);before=premix.read_bytes();old_work=session.work
        receipt=preserve_completed_render(session.work,tmp_path/'checkpoints',reason='encoding failed')
        assert not premix.exists()
        assert session.metrics['finishing_checkpoint']==str(receipt)
    assert not old_work.exists()
    state=load_finishing_checkpoint(receipt)
    assert state['premix'].read_bytes()==before
    assert state['receipt']['preserved'] and not state['receipt']['delivered']


@pytest.mark.parametrize('change',['incomplete','samples','geometry'])
def test_invalid_or_incomplete_audio_is_never_moved(tmp_path,change):
    work=tmp_path/'work';work.mkdir();premix,rendered=fixture(work)
    if change=='incomplete':rendered['assembly_verification']['verified']=False
    if change=='geometry':rendered['total_frames']+=1
    if change=='samples':sf.write(premix,np.zeros((16001,2)),8000,subtype='FLOAT')
    (work/'render.json').write_text(json.dumps(rendered))
    with pytest.raises(ValueError):preserve_completed_render(work,tmp_path/'retained',reason='late failure')
    assert premix.exists()


def test_checkpoint_cannot_be_saved_inside_disappearing_scratch(tmp_path):
    with execution() as session:
        premix,_=fixture(session.work)
        with pytest.raises(ValueError):preserve_completed_render(session.work,session.work/'checkpoint',reason='failed')
        assert premix.exists()


def test_retained_pcm_is_rechecked_before_finishing(tmp_path):
    work=tmp_path/'work';work.mkdir();premix,_=fixture(work)
    receipt=preserve_completed_render(work,tmp_path/'retained',reason='failed')
    saved=Path(json.loads(receipt.read_text())['premix'])
    sf.write(saved,np.zeros((16001,2)),8000,subtype='FLOAT')
    with pytest.raises(ValueError):load_finishing_checkpoint(receipt)


def test_changed_render_provenance_is_not_accepted(tmp_path):
    work=tmp_path/'work';work.mkdir();fixture(work)
    receipt=preserve_completed_render(work,tmp_path/'retained',reason='failed')
    metadata=receipt.parent/'render.json';value=json.loads(metadata.read_text());value['transitions']=[]
    metadata.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='metadata changed'):load_finishing_checkpoint(receipt)


@pytest.mark.parametrize('fail,compressed',[(False,False),(True,False),(False,True)])
def test_finishing_calls_no_source_or_render_stage_and_retains_input_on_failure(tmp_path,monkeypatch,fail,compressed):
    from superdj.checkpoints import finish_checkpoint
    work=tmp_path/'work';work.mkdir();fixture(work)
    for name,value in [('effective_records.json',[]),('effective_plan.json',{}),('prepared.json',{})]:
        (work/name).write_text(json.dumps(value))
    output=tmp_path/'output'
    receipt=preserve_completed_render(work,tmp_path/'retained',reason='late failure',
        finishing_options={'name':'set','output':str(output),'target_lufs':-14.,'mp3':False})
    monkeypatch.setattr('superdj.cues.runtime_config',lambda:{'bitwize':'audited','scratch_root':str(tmp_path/'scratch')})
    def forbidden(*args,**kwargs):pytest.fail('Finishing reentered source/render processing')
    monkeypatch.setattr('superdj.analysis.analyze_track',forbidden)
    monkeypatch.setattr('superdj.render.render_plan',forbidden)
    monkeypatch.setattr('superdj.adapters.prepare_tracks',forbidden)
    seen=[]
    def master(source,target,*args,**kwargs):
        seen.append('master')
        if fail:raise RuntimeError('simulated master process failure')
        result = {'path':str(target)}
        if compressed:
            target.write_bytes(b'verified export fixture')
            result['provenance'] = {'bounded_master': {'compressed_private_master': {'witness': 1}}}
        return result
    def finish(*args,**kwargs):
        seen.append('final_checks_and_export')
        if compressed:
            assert kwargs['compressed_master_proof'] == {'witness': 1}
            assert kwargs['consume_private_master'] is True
            args[1].rename(output/'set.flac')
        else:
            assert 'compressed_master_proof' not in kwargs
            (output/'set.flac').write_bytes(b'verified export fixture')
        return {'verified':True},{'flac':{'path':str(output/'set.flac')}}
    monkeypatch.setattr('superdj.adapters.master_set',master)
    monkeypatch.setattr('superdj.finishing.finish_verified',finish)
    monkeypatch.setattr('superdj.delivery.make_cue',lambda manifest:'cue')
    monkeypatch.setattr('superdj.history.register_manifest',lambda *args,**kwargs:{'registered':False})
    if fail:
        with pytest.raises(RuntimeError,match='simulated master'):finish_checkpoint(receipt)
        assert seen==['master']
        assert not json.loads(receipt.read_text())['delivered']
    else:
        result=finish_checkpoint(receipt, replay_pcm=compressed, compressed_pcm=compressed)
        assert (output/'set.flac').read_bytes()==b'verified export fixture'
        assert result['mastering']['rhythm_preservation']['verified']
        assert seen==['master','final_checks_and_export']
    assert load_finishing_checkpoint(receipt)['premix'].is_file()


@pytest.mark.parametrize('corrupt',[False,True])
def test_publication_retry_reuses_verified_exports_and_refuses_changed_audio(tmp_path,monkeypatch,corrupt):
    from superdj.checkpoints import finish_checkpoint
    work=tmp_path/'work';work.mkdir();fixture(work)
    for name,value in [('effective_records.json',[]),('effective_plan.json',{}),('prepared.json',{})]:
        (work/name).write_text(json.dumps(value))
    output=tmp_path/'output'
    receipt=preserve_completed_render(work,tmp_path/'retained',reason='phase handoff',
        finishing_options={'name':'set','output':str(output),'target_lufs':-14.,'mp3':False})
    monkeypatch.setattr('superdj.cues.runtime_config',lambda:{'bitwize':'audited','scratch_root':str(tmp_path/'scratch'),
        'delivery_root':str(tmp_path/'ready')})
    calls=[]
    def master(*args,**kwargs):calls.append('master');return {}
    def finish(*args,**kwargs):
        calls.append('export');(output/'set.flac').write_bytes(b'verified export fixture')
        return {'verified':True},{'flac':{'path':str(output/'set.flac')}}
    def publish(*args,**kwargs):
        calls.append('publish')
        if calls.count('publish')==1:raise OSError('temporary publication failure')
        return {'flac':'delivered'}
    monkeypatch.setattr('superdj.adapters.master_set',master)
    monkeypatch.setattr('superdj.finishing.finish_verified',finish)
    monkeypatch.setattr('superdj.delivery.make_cue',lambda manifest:'cue')
    monkeypatch.setattr('superdj.delivery.publish_pair',publish)
    monkeypatch.setattr('superdj.history.register_manifest',lambda *args,**kwargs:{'registered':False})
    with pytest.raises(OSError,match='temporary publication'):finish_checkpoint(receipt)
    assert calls==['master','export','publish']
    if corrupt:
        (output/'set.flac').write_bytes(b'changed export')
        with pytest.raises(ValueError,match='export changed'):finish_checkpoint(receipt)
        assert calls==['master','export','publish']
    else:
        assert finish_checkpoint(receipt)['delivery']['flac']=='delivered'
        assert calls==['master','export','publish','publish']
        assert json.loads(receipt.read_text())['delivered']is True
