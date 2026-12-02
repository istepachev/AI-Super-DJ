"""Recovery must not remeasure unchanged sources; changed evidence must invalidate."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from pathlib import Path
import threading

import pytest

from superdj.execution import cached, execution
from superdj.render_index import enable


@pytest.mark.parametrize('stage', ['native_clock', 'prepared_measurements'])
def test_repeated_recovery_reuses_metadata_after_ram_eviction(stage, tmp_path):
    source=tmp_path/'audio.wav'; source.write_bytes(b'checked source')
    calls=[]
    with execution() as session:
        index=enable(session,'programme')
        def produce():
            calls.append(1)
            return {'path':str(source),'calibration':None,'values':[1,2,3]}
        def run(**options):
            return cached(stage,{'audio':source,**options},produce,session.work)
        original=run(rate=48000)
        original['values'].append(99)
        # A long set can evict RAM metadata. The run-owned metadata still works.
        index.results.clear(); index.result_bytes=0
        assert run(rate=48000)['values']==[1,2,3]
        assert calls==[1]
        run(rate=44100)
        source.write_bytes(b'changed source')
        run(rate=48000)
        assert len(calls)==3
        assert session.metrics['counts'][stage+'_index_hits']==1
        assert index.metrics['fresh_candidates']==0
        assert not any(p.suffix=='.wav' for p in index.temporary_root.iterdir())


@pytest.mark.parametrize('stage', ['native_clock', 'prepared_measurements'])
def test_identical_metadata_requests_are_single_flight(stage, tmp_path):
    source=tmp_path/'source';source.write_bytes(b'input')
    entered=threading.Event();release=threading.Event();calls=[]
    with execution() as session:
        enable(session,'programme')
        def produce():
            calls.append(1);entered.set()
            assert release.wait(5)
            return {'checked':True}
        def run():return cached(stage,{'audio':source},produce,session.work)
        with ThreadPoolExecutor(max_workers=2) as pool:
            first=pool.submit(copy_context().run,run)
            assert entered.wait(5)
            second=pool.submit(copy_context().run,run)
            release.set()
            assert first.result()==second.result()=={'checked':True}
        assert calls==[1]


def test_measurement_exceptions_are_never_cached(tmp_path):
    source=tmp_path/'source';source.write_bytes(b'input');calls=[]
    with execution() as session:
        enable(session,'programme')
        def fail():calls.append(1);raise OSError('decoder failed')
        for _ in range(2):
            with pytest.raises(OSError):cached('prepared_measurements',{'audio':source},fail,session.work)
        assert len(calls)==2


def test_prepared_measurement_rebinds_identical_renamed_input(tmp_path, monkeypatch):
    from superdj.adapters import measure_prepared
    source=tmp_path/'a.wav';alias=tmp_path/'b.wav'
    source.write_bytes(b'input');alias.write_bytes(source.read_bytes());calls=[]
    def measure(path,**options):
        calls.append(str(path));return {'path':str(path),'integrated_lufs':-14.2,'full_decode_ok':True}
    monkeypatch.setattr('superdj.quality.measure_audio',measure)
    # This unit test is about identity and measurement reuse, not an actual
    # decoder. Keep it independent of the workstation's FFmpeg installation.
    monkeypatch.setattr('superdj.audio.ffmpeg_executable', lambda _: 'fixture-decoder')
    with execution() as session:
        enable(session,'programme')
        records=[{'id':'a'},{'id':'b'}]
        prepared={'a':{'path':str(source)},'b':{'path':str(alias)}}
        result=measure_prepared(records,prepared,session.work)
        assert len(calls)==1
        assert result['b']['source_measurements']['path']==str(alias.resolve())
        assert all(row['loudness_lufs']==-14.2 for row in records)
