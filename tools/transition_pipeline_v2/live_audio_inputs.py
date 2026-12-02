"""Restore archived bytes before the original digest; pin only current inputs."""
from pathlib import Path
from contextlib import contextmanager
from collections import OrderedDict,Counter
_current=set();_restoring=Counter();_recent=OrderedDict()
METRICS=dict(restored_before_digest=0,restored_files=0,maximum_recent_paths=0)

def paths(rows,files):
 out=set()
 def add(value):
  if isinstance(value,str):
   p=Path(value)
   if p.is_absolute()and p.suffix.lower()in('.wav','.npz','.f32'):out.add(str(p.resolve()))
 for view in files.values():
  if isinstance(view,dict):
   for field in('path','vocal_path','drum_path'):add(view.get(field))
 for row in rows:
  for view in(row.get('kick_evidence')or{}).values():
   if isinstance(view,dict):add(view.get('path'))
  view=row.get('vocal_stem')or{}
  for field in('path','drums_path'):add(view.get(field))
 assert len(out)<=512
 return out

def set_current(rows,files):
 global _current
 _current=paths(rows,files);_recent.clear()

def keep():return _current|set(_restoring)|set(_recent)

@contextmanager
def restored_digests(session):
 import result_archive as archive
 original_digest=session.digest;original_ensure=archive.ensure
 def ensure(path,owner):
  p=Path(path)
  if p.is_file():return original_ensure(path,owner)
  key=str(p.resolve());_restoring[key]+=1;completed=False
  try:
   result=original_ensure(path,owner);completed=result.is_file();return result
  finally:
   _restoring[key]-=1
   if not _restoring[key]:del _restoring[key]
   if completed:
    __import__('cold_baseline_inputs').touched(p)
    _recent[key]=None;_recent.move_to_end(key)
    while len(_recent)>5:_recent.popitem(last=False)
    METRICS['restored_files']+=1;METRICS['maximum_recent_paths']=max(METRICS['maximum_recent_paths'],len(_recent))
 def digest(path):
  p=Path(path)
  if not p.is_file():
   row=archive.rd().get(str(p))
   if row is not None:
    if row.get('verified_full_original_bytes')is not True:raise RuntimeError('Unverified generated audio archive')
    # Reuse the installed exact logical-content identity. It checks the live
    # archive/base byte hashes through the original Session.digest machinery.
    # The original Native hit still executes its full lease.verify afterwards;
    # no OS owner/registry/resource decision is replaced or memoized here.
    from superdj.execution import identity
    proof=identity(p)
    if isinstance(proof,dict)and proof.get('sha256')==row['sha256']and proof.get('bytes')==row['bytes']:
     METRICS['verified_archive_digest_reads']=METRICS.get('verified_archive_digest_reads',0)+1
     return proof['sha256']
    archive.ensure(p,session);METRICS['restored_before_digest']+=1
  # Keep every original digest/stat/content check, including ordinary errors.
  return original_digest(path)
 archive.ensure=ensure;session.digest=digest
 try:
  with __import__('sealed_input_archives').readable_archives(session),__import__('exact_region_memo').installed():yield
 finally:
  if archive.ensure is not ensure or session.digest is not digest:raise RuntimeError('Live input restoration scope changed')
  assert not _restoring
  archive.ensure=original_ensure;session.digest=original_digest
  _recent.clear()
