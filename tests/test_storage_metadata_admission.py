"""Fast metadata admission must not turn a prior scan into new permission."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading

import pytest

from superdj import storage, storage_budget as budget_module
from superdj.storage_budget import StorageLimitError, WorkBudget, tree_bytes


def test_parent_already_covered_by_scan_does_not_read_run_markers(tmp_path, monkeypatch):
    root=tmp_path/'work';parent=root/'scratch';parent.mkdir(parents=True)
    budget=WorkBudget(1000,[root]);budget.watch_parent(parent)
    (parent/'a').mkdir();(parent/'a'/'pcm.wav').write_bytes(b'a'*4)
    monkeypatch.setattr(budget_module,'owned_roots',lambda _:pytest.fail('redundant owner scan'))
    assert budget.usage()==4
    # A new neighbour and its data still count, irrespective of its marker.
    (parent/'b').mkdir();(parent/'b'/'pcm.wav').write_bytes(b'b'*6)
    assert budget.usage()==10


def test_tree_root_link_rejected_without_following(tmp_path):
    outside=tmp_path/'music';outside.mkdir();song=outside/'song.wav';song.write_bytes(b'keep')
    root=tmp_path/'link'
    try:root.symlink_to(outside,target_is_directory=True)
    except OSError:pytest.skip('symlink unavailable')
    with pytest.raises(StorageLimitError):tree_bytes(root)
    assert song.read_bytes()==b'keep'


def test_compact_metadata_does_not_change_ordinary_report_bytes(tmp_path):
    value={'artist':'Жилин ∞','escaped':'a\nb','items':[1,{'s':2}]}
    legacy=tmp_path/'legacy.json';new=tmp_path/'new.json'
    legacy.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    storage.write_json(new,value)
    assert new.read_bytes()==legacy.read_bytes()
    root=tmp_path/'work';root.mkdir();budget=WorkBudget(64*1024**2,[root])
    target=root/'record.json';written=budget.write_metadata(target,value)
    assert written==target.stat().st_size==len(storage._encode_json(value,compact=True))
    assert json.loads(target.read_bytes())==value
    assert written<new.stat().st_size


def test_metadata_batch_scans_for_each_block_not_for_each_known_record(tmp_path,monkeypatch):
    root=tmp_path/'work';root.mkdir();budget=WorkBudget(64*1024**2,[root])
    # Seed the owned cross-process lock, then count only actual batch checks.
    budget.write_metadata(root/'initial.json',{'n':0})
    import os
    module, name = budget_module, 'tree_bytes'
    if os.name == 'nt':
        from superdj import windows_storage_scan
        module, name = windows_storage_scan, 'windows_tree_bytes'
    scans=[];original=getattr(module, name)
    def scan(path):
        scans.append(Path(path))
        return original(path)
    monkeypatch.setattr(module, name, scan)
    monkeypatch.setattr(budget_module,'METADATA_BATCH_BYTES',90)
    rows=[(root/f'{i}.json',{'x':'a'*25}) for i in range(5)]
    assert budget.write_metadata_batch(rows)==5
    # Serialized payloads are 33 bytes each: 2+2+1, each freshly checked
    # before and after the block rather than five independent admissions.
    assert scans==[root]*6
    assert all(json.loads(p.read_bytes())==v for p,v in rows)


def test_external_growth_before_next_metadata_admission_refuses_without_write(tmp_path):
    root=tmp_path/'work';root.mkdir();budget=WorkBudget(12000,[root])
    budget.write_metadata(root/'first.json',{'ok':True})
    (root/'external.wav').write_bytes(b'x'*11000)
    new=root/'second.json'
    with pytest.raises(StorageLimitError):budget.write_metadata(new,{'ok':True})
    assert not new.exists() and (root/'external.wav').stat().st_size==11000


def test_external_growth_within_batch_is_observed_by_whole_tree_post_check(tmp_path,monkeypatch):
    root=tmp_path/'work';root.mkdir();budget=WorkBudget(12000,[root])
    original=budget._write_metadata_item
    def write(target,payload):
        original(target,payload)
        if target.name=='first.json':(root/'external.wav').write_bytes(b'x'*13000)
    monkeypatch.setattr(budget,'_write_metadata_item',write)
    with pytest.raises(StorageLimitError):
        budget.write_metadata_batch([(root/'first.json',{'n':1}),(root/'second.json',{'n':2})])
    # A service failure does not authorize removal of somebody else's data;
    # completed atomic metadata remain valid for diagnostics/recovery.
    assert (root/'external.wav').stat().st_size==13000
    assert json.loads((root/'first.json').read_bytes())=={'n':1}
    assert json.loads((root/'second.json').read_bytes())=={'n':2}


def test_concurrent_metadata_writers_share_physical_admission(tmp_path):
    root=tmp_path/'work';root.mkdir()
    first=WorkBudget(9000,[root]);second=WorkBudget(9000,[root])
    barrier=threading.Barrier(2)
    def write(budget,name):
        barrier.wait(timeout=5)
        try:budget.write_metadata(root/name,{'x':'a'*4000})
        except StorageLimitError:return False
        return True
    with ThreadPoolExecutor(max_workers=2) as pool:
        a=pool.submit(write,first,'a.json');b=pool.submit(write,second,'b.json')
        assert sorted([a.result(timeout=10),b.result(timeout=10)])==[False,True]
    assert tree_bytes(root)<=9000


def test_batch_rejects_outside_destination_before_mkdir_or_lock(tmp_path):
    root=tmp_path/'work';root.mkdir();budget=WorkBudget(64*1024**2,[root])
    outside=tmp_path/'outside'/'record.json'
    with pytest.raises(StorageLimitError):budget.write_metadata_batch([(outside,{'a':1})])
    assert not outside.parent.exists() and not (root/'.storage').exists()


def test_unadmitted_first_write_does_not_create_control_file(tmp_path):
    root=tmp_path/'work';root.mkdir();budget=WorkBudget(100,[root])
    with pytest.raises(StorageLimitError):budget.write_metadata(root/'record.json',{'a':1})
    assert list(root.iterdir())==[]


def test_unadmitted_empty_control_file_is_not_extended(tmp_path):
    root=tmp_path/'work';(root/'.storage').mkdir(parents=True)
    lock=root/'.storage'/'metadata-quota.lock';lock.touch()
    budget=WorkBudget(100,[root])
    with pytest.raises(StorageLimitError):budget.write_metadata(root/'record.json',{'a':1})
    assert lock.stat().st_size==0 and not (root/'record.json').exists()


def test_metadata_lock_link_is_refused_without_writing_target(tmp_path):
    root=tmp_path/'work';root.mkdir();outside=tmp_path/'music';outside.mkdir()
    try:(root/'.storage').symlink_to(outside,target_is_directory=True)
    except OSError:pytest.skip('symlink unavailable')
    budget=WorkBudget(64*1024**2,[root])
    with pytest.raises(StorageLimitError):budget.write_metadata(root/'record.json',{'a':1})
    assert not (outside/'metadata-quota.lock').exists()
    assert not (root/'record.json').exists()
