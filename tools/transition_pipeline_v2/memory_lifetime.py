"""At most five cached DSP results, released after each source/pair unit."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
import inspect,hashlib,ast,textwrap,time,json,os
from superdj import derived_audio as dsp
MAX_ENTRIES=5
EXPECTED_GET='f9daf548a31ba1eae74f18e092024bd139605de571926b807d4c5c24133bba86'
DEPTH=ContextVar('private_audio_unit_depth',default=0)
MEMO=None
METRICS=dict(completed_units=0,largest_retained_entry_count=0,released_bytes=0)

def set_signal_memo(memo):
 global MEMO
 if MEMO is not None:raise RuntimeError('Signal memo already bound')
 MEMO=memo;MEMO.max_entries=min(5,MEMO.max_entries)

@contextmanager
def policy():
 original=dsp.DerivedAudio;source=inspect.getsource(original.get)
 if hashlib.sha256(source.encode()).hexdigest()!=EXPECTED_GET:raise RuntimeError('DSP buffer implementation changed; retain original checks')
 tree=ast.parse(textwrap.dedent(source));loops=[n for n in ast.walk(tree)if isinstance(n,ast.While)]
 if len(loops)!=1:raise RuntimeError('DSP cache eviction structure changed')
 loops[0].test=ast.parse('self.entries and (self.bytes + size > self.limit_bytes or len(self.entries) >= MAX_ENTRIES)',mode='eval').body
 namespace=dict(dsp.__dict__,MAX_ENTRIES=MAX_ENTRIES)
 exec(compile(ast.fix_missing_locations(tree),'<bounded-dsp-buffer-count>','exec'),namespace)
 class Limited(original):get=namespace['get']
 dsp.DerivedAudio=Limited
 try:yield
 finally:
  if dsp.DerivedAudio is not Limited:raise RuntimeError('DSP buffer policy changed unexpectedly')
  dsp.DerivedAudio=original
  if MEMO is not None:
   with MEMO.lock:MEMO.values.clear();MEMO.bytes=0

def audio_unit(function):
 @wraps(function)
 def run(original,stage,deps,producer,owned):
  if stage not in ('clip','overlap')or DEPTH.get():return function(original,stage,deps,producer,owned)
  token=DEPTH.set(1)
  try:
   with dsp.derived_scope()as cache:
    try:return function(original,stage,deps,producer,owned)
    finally:
     count=len(cache.entries);size=cache.bytes
     if count>MAX_ENTRIES:raise RuntimeError('DSP buffer count exceeded its hard bound')
     METRICS['completed_units']+=1;METRICS['largest_retained_entry_count']=max(METRICS['largest_retained_entry_count'],count);METRICS['released_bytes']+=size
     # Remove strong references at this boundary, including numerical feature
     # copies. Original source/pair receipts and every audio file remain intact.
     cache.entries.clear();cache.bytes=0
     if MEMO is not None:
      with MEMO.lock:MEMO.values.clear();MEMO.bytes=0
  finally:DEPTH.reset(token)
 return run
