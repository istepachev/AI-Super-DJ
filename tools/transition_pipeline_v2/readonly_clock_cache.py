"""Read exact existing native-clock results before write-stage admission.
Misses and every producer retain the unchanged SDK path and all its guards.
No files, aliases, archive restores, measurements or audio are created on a hit.
"""
from pathlib import Path
from copy import deepcopy
from contextlib import contextmanager
import json,hashlib
from native_store import plain
MISS=object()

def digest(value):return hashlib.sha256(json.dumps(plain(value),sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()

def lookup(store,deps):
 session=store.session
 binding=dict(dependencies=plain(deps),source_sha256=session.digest(deps['path']),engine=session.objects.engine_for('native_clock'))
 path=store.root/(digest(binding)+'.json')
 if not path.is_file():return MISS
 item=json.loads(path.read_text('utf8'))
 if item['binding']!=binding or digest(item['value'])!=item['value_sha256']:raise RuntimeError('Retained CUE measurement integrity mismatch')
 return deepcopy(item['value'])

@contextmanager
def installed(store,native=None,lease=None,*,before_native=None):
 import superdj.execution as execution
 original=execution.cached
 def existing_or_guarded(stage,dependencies,producer,owned):
  if stage=='native_clock'and execution.current()is store.session:
   value=lookup(store,dependencies)
   if value is not MISS:
    store.hits+=1;store.session.count('native_clock_readonly_hits');return value
  if stage=='clip'and native is not None and execution.current()is native.session:
   if before_native is not None:before_native(dependencies)
   from readonly_native import lookup_native,MISS as NATIVE_MISS
   value=lookup_native(native,dependencies)
   if value is not NATIVE_MISS:
    if lease is None:raise RuntimeError('Native read-only hit requires the current lease')
    lease.verify();native.session.count('native_readonly_hits');return value
  return original(stage,dependencies,producer,owned)
 execution.cached=existing_or_guarded
 try:yield
 finally:
  if execution.cached is not existing_or_guarded:raise RuntimeError('Read-only clock cache scope changed unexpectedly')
  execution.cached=original
