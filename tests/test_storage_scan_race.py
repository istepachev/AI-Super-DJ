"""A completed neighbour session cannot crash a live programme's space scan."""
from pathlib import Path
import os
import pytest
from superdj.storage_budget import tree_bytes, owned_roots


@pytest.mark.skipif(os.name != 'nt', reason='Windows native directory enumeration')
def test_native_scan_counts_same_bytes_and_keeps_bounds(tmp_path):
    from superdj.storage_budget import StorageLimitError
    from superdj.windows_storage_scan import windows_tree_bytes

    sub = tmp_path / 'деки'
    sub.mkdir()
    (tmp_path / 'mix.wav').write_bytes(b'1234')
    (sub / 'deck.wav').write_bytes(b'56789')
    assert windows_tree_bytes(tmp_path) == tree_bytes(tmp_path) == 9
    with pytest.raises(StorageLimitError, match='too many entries'):
        windows_tree_bytes(tmp_path, max_entries=2)


def test_directory_disappears_after_scan_discovery(tmp_path, monkeypatch):
    vanished=tmp_path/'completed';vanished.mkdir()
    (tmp_path/'retained').write_bytes(b'keep')
    original=os.scandir
    def scan(path):
        if Path(path)==vanished:
            vanished.rmdir()
        return original(path)
    monkeypatch.setattr(os,'scandir',scan)
    assert tree_bytes(tmp_path)==4


def test_file_disappears_between_listing_and_stat(tmp_path, monkeypatch):
    doomed=tmp_path/'finished';doomed.write_bytes(b'temporary')
    (tmp_path/'retained').write_bytes(b'keep')
    original=os.scandir
    class Entry:
        def __init__(self,entry):self.entry=entry
        def stat(self,**options):
            if Path(self.entry.path)==doomed:
                doomed.unlink()
                raise FileNotFoundError(str(doomed))
            return self.entry.stat(**options)
        def __getattr__(self,name):return getattr(self.entry,name)
    class Scan:
        def __init__(self,path):self.stream=original(path)
        def __iter__(self):return (Entry(entry) for entry in self.stream)
        def __enter__(self):return self
        def __exit__(self,*args):self.stream.close()
    monkeypatch.setattr(os,'scandir',Scan)
    assert tree_bytes(tmp_path)==4


def test_permission_refusals_are_not_ignored(tmp_path, monkeypatch):
    blocked=tmp_path/'protected';blocked.mkdir()
    original=os.scandir
    def scan(path):
        if Path(path)==blocked:raise PermissionError('Protected')
        return original(path)
    monkeypatch.setattr(os,'scandir',scan)
    with pytest.raises(PermissionError):tree_bytes(tmp_path)


def test_owner_marker_disappears_during_completed_session_cleanup(tmp_path, monkeypatch):
    folder=tmp_path/'finished';folder.mkdir()
    marker=folder/'.superdj-run.json';marker.write_text('{"schema":"superdj-temporary-v1","pid":1}')
    original=Path.read_text
    def read(path,*args,**options):
        if path==marker:marker.unlink()
        return original(path,*args,**options)
    monkeypatch.setattr(Path,'read_text',read)
    assert owned_roots(tmp_path)==[]
