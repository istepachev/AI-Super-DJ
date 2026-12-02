"""Bounded exact numeric evidence cache; no PCM retained and no pass inferred.

The key includes every sample, array dtype/shape and every original argument.
Only deterministic measurement functions are wrapped. Source/map changes miss.
"""
import copy,hashlib,inspect,pickle,threading,time
from collections import OrderedDict
from contextlib import contextmanager
class SignalMemo:
 def __init__(self,*,max_entries=256,max_bytes=16*1024*1024):
  self.max_entries=max_entries;self.max_bytes=max_bytes;self.values=OrderedDict();self.bytes=0
  self.lock=threading.RLock();self.metrics={'hits':0,'misses':0,'producer_seconds':0.,'key_seconds':0.}
 def wrap(self,function,*,reference_subset=False):
  code=hashlib.sha256(inspect.getsource(function).encode()).digest()
  def measured(*args,**kwargs):
   source_rows=(args[0]if args else kwargs['rows'])if reference_subset else None
   before=time.perf_counter()
   payload=pickle.dumps((args,kwargs),protocol=5)
   key=hashlib.sha256(code+payload).digest();del payload
   with self.lock:
    self.metrics['key_seconds']+=time.perf_counter()-before
    item=self.values.get(key)
    if item is not None:
     self.values.move_to_end(key);self.metrics['hits']+=1
     value=copy.deepcopy(item[0])
     return [source_rows[i]for i in value]if reference_subset else value
    self.metrics['misses']+=1
   before=time.perf_counter();result=function(*args,**kwargs)
   with self.lock:self.metrics['producer_seconds']+=time.perf_counter()-before
   if reference_subset:
    indices={id(row):i for i,row in enumerate(source_rows)}
    if any(id(row)not in indices for row in result):raise RuntimeError('Source-family output no longer preserves input-row identity')
    value=[indices[id(row)]for row in result]
   else:value=copy.deepcopy(result)
   size=len(pickle.dumps(value,protocol=5))
   if size<=self.max_bytes:
    with self.lock:
     if key in self.values:self.bytes-=self.values.pop(key)[1]
     while self.values and(self.bytes+size>self.max_bytes or len(self.values)>=self.max_entries):
      _,old=self.values.popitem(last=False);self.bytes-=old[1]
     self.values[key]=(value,size);self.bytes+=size
   return result
  measured.__name__=function.__name__;measured.__module__=function.__module__
  return measured
 @contextmanager
 def installed(self,module):
  originals={name:getattr(module,name)for name in ('attack_events','isolated_events','template_attack_rows','repeated_attacks')}
  for name,fn in originals.items():setattr(module,name,self.wrap(fn,reference_subset=name=='repeated_attacks'))
  try:yield self
  finally:
   for name,fn in originals.items():setattr(module,name,fn)
