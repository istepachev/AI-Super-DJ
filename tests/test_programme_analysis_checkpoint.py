"""A service interruption must not discard already verified source analysis."""
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pytest
import soundfile as sf

from superdj import analysis, cues, programme, stems
from superdj.execution import execution


def test_programme_analysis_survives_interruption_and_rechecks_source_content(tmp_path, monkeypatch):
    from superdj.audio import ffmpeg_executable
    try:
        decoder=ffmpeg_executable()
    except FileNotFoundError:
        pytest.skip('Actual decoder required')
    monkeypatch.setattr(cues,'configuration',lambda:None)
    monkeypatch.setattr(stems,'configuration',lambda:None)
    work=tmp_path/'work';work.mkdir();output=tmp_path/'output';output.mkdir()
    tracks=[];rate=22050;times=np.arange(8*rate)/rate
    for key,frequency in [('a',440),('b',550)]:
        path=tmp_path/f'{key}.wav';sf.write(path,.1*np.sin(2*np.pi*frequency*times),rate,subtype='FLOAT')
        tracks.append({'id':key,'path':str(path)})
    grid=tmp_path/'grids.json'
    grid.write_text(json.dumps({row['id']:{'bpm':120,'first_downbeat_s':.25,'meter':4,'reviewed':True} for row in tracks}))
    playlist={'tracks':tracks};request=programme.ProgrammeRequest(420)
    def args(session):
        return SimpleNamespace(work=str(work),output=str(output),name='test',grid_json=str(grid),ffmpeg=decoder,
            backend='librosa',cache=str(session.root),checkpoint='final0',device='cpu',download_model=False,
            _programme_playlist=playlist,noise_profiles=None,prepared=None)
    monkeypatch.setattr(programme,'recover_programme',lambda _args,records,*unused,**kwargs:records)
    real_analyze=analysis.analyze_track
    def interrupted(path,**kwargs):
        if kwargs['track_id']=='b':raise OSError('synthetic worker interruption')
        return real_analyze(path,**kwargs)
    monkeypatch.setattr(analysis,'analyze_track',interrupted)
    with execution(scratch_root=tmp_path/'scratch',jobs=1) as first:
        root=first.root
        with pytest.raises(OSError,match='worker interruption'):
            programme.run(args(first),playlist,request,first)
    assert not root.exists()
    assert len(list((work/'analysis-checkpoint'/'analysis').glob('*.digest.json')))==1
    progress=json.loads((work/'analysis_progress.json').read_text(encoding='utf-8'))
    assert progress['status']=='analysis_failed' and set(progress['completed'])=={'a'}
    assert progress['failed']['type']=='OSError'
    monkeypatch.setattr(analysis,'analyze_track',real_analyze)
    with execution(scratch_root=tmp_path/'scratch',jobs=1) as second:
        records=programme.run(args(second),playlist,request,second)
        assert second.metrics['counts']['analysis_hits']==1
        assert second.metrics['counts']['analysis_misses']==1
    first_identity=records[0]['provenance']['source_sha256']
    sf.write(Path(tracks[0]['path']),.1*np.sin(2*np.pi*660*times),rate,subtype='FLOAT')
    with execution(scratch_root=tmp_path/'scratch',jobs=1) as third:
        records=programme.run(args(third),playlist,request,third)
        assert third.metrics['counts']['analysis_hits']==1
        assert third.metrics['counts']['analysis_misses']==1
    assert records[0]['provenance']['source_sha256']!=first_identity
    progress=json.loads((work/'analysis_progress.json').read_text(encoding='utf-8'))
    assert progress['status']=='analysis_complete' and len(progress['completed'])==2


def test_retained_pool_reuses_admitted_reserves_and_updates_changed_probe(tmp_path,monkeypatch):
    from copy import deepcopy
    paths=[]
    for key in 'abcd':
        p=tmp_path/f'{key}.flac';p.write_bytes(key.encode());paths.append(p)
    request=programme.ProgrammeRequest(420,reserve_count=1)
    initial=programme.select_pool(paths,request,allow_repeats=True,probe=lambda path:(330,48000))
    saved=deepcopy(initial)
    records=[{**track,'source_sha256':probe['source_sha256']} for track,probe in zip(saved['tracks'],saved['programme']['source_probes'])]
    grown=programme.expand_reserve_batch(saved,records,request,probe=lambda path:(330,48000))
    changed=Path(grown[0]['path']);changed.write_bytes(b'changed source')
    probes=[]
    def probe(path,ffprobe):
        probes.append(path);return 340,48000
    monkeypatch.setattr(programme,'_probe',probe)
    actual=programme._resume_playlist(initial,saved,request,allow_repeats=True,ffprobe='unused')
    assert len(actual['tracks'])==4 and probes==[changed]
    row=next(row for row in actual['programme']['source_probes'] if Path(row['path'])==changed)
    assert row['duration_seconds']==340
    assert row['source_sha256']==__import__('hashlib').sha256(b'changed source').hexdigest()


def test_retained_folder_accepts_new_material_after_capacity_shortage(tmp_path):
    paths=[]
    for key in 'abcd':
        path=tmp_path/f'{key}.flac';path.write_bytes(key.encode());paths.append(path)
    request=programme.ProgrammeRequest(420,reserve_count=1)
    saved=programme.select_pool(paths[:3],request,allow_repeats=True,probe=lambda path:(330,48000))
    original=list(saved['tracks'])
    assert programme.append_new_folder_sources(saved,paths,allow_repeats=True)==[str(paths[3].resolve())]
    assert saved['tracks']==original and saved['programme']['remaining_paths']==[str(paths[3].resolve())]
    assert programme.append_new_folder_sources(saved,paths,allow_repeats=True)==[]


def test_native_run_preserves_new_backlog_from_make_resume(tmp_path):
    from copy import deepcopy
    paths=[]
    for key in 'abcd':
        path=tmp_path/f'{key}.flac';path.write_bytes(key.encode());paths.append(path)
    request=programme.ProgrammeRequest(420,reserve_count=1)
    saved=programme.select_pool(paths[:3],request,allow_repeats=True,probe=lambda path:(330,48000))
    initial=deepcopy(saved);programme.append_new_folder_sources(initial,paths,allow_repeats=True)
    work=tmp_path/'work';work.mkdir();output=tmp_path/'out';output.mkdir()
    (work/'programme_playlist.json').write_text(json.dumps(saved),encoding='utf8')
    incoming=work/'playlist.json';incoming.write_text(json.dumps(initial),encoding='utf8')
    args=SimpleNamespace(work=str(work),output=str(output),name='same',playlist=str(incoming),allow_repeats=True,
        style='zhilin',harmonic_mode='mood',energy_arc='build',mode='auto',ffprobe='unused')
    resumed=programme.run_playlist(args,request)
    assert resumed['tracks']==saved['tracks']
    assert resumed['programme']['remaining_paths']==[str(paths[3].resolve())]
