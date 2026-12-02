"""One exact bounded warp calculation per immutable source context and controls."""
from contextlib import contextmanager
from collections import OrderedDict
from copy import deepcopy
import hashlib,json,threading,pickle
from native_store import plain
class WarpMemo:
 def __init__(self,maximum=256):self.maximum=maximum;self.values=OrderedDict();self.hits=0;self.misses=0
 def call(self,original,context,record,**kwargs):
  # Context already binds the complete records/prepared/profiles/controls.
  binding=dict(context=context,source=record['id'],arguments=plain(kwargs))
  key=hashlib.sha256(json.dumps(binding,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
  if key in self.values:
   self.values.move_to_end(key);self.hits+=1;return deepcopy(self.values[key])
  value=original(record,**kwargs);self.misses+=1;self.values[key]=deepcopy(value)
  while len(self.values)>self.maximum:self.values.popitem(last=False)
  return value
 def frames(self,original,context,record,**kwargs):
  key=hashlib.sha256(pickle.dumps((context,record['id'],kwargs),protocol=5)).digest()
  if key in self.values:
   self.values.move_to_end(key);self.hits+=1;return self.values[key]
  frames=original(record,**kwargs)['output_frames'];self.misses+=1;self.values[key]=frames
  while len(self.values)>self.maximum:self.values.popitem(last=False)
  return frames
 @contextmanager
 def installed(self,context):
  import superdj.render as render
  original=render._warp_anchors;owner=threading.get_ident()
  def exact(record,**kwargs):
   if threading.get_ident()!=owner:return original(record,**kwargs)
   return self.call(original,context,record,**kwargs)
  render._warp_anchors=exact
  try:yield
  finally:
   if render._warp_anchors is not exact:raise RuntimeError('Warp memo scope changed unexpectedly')
   render._warp_anchors=original
