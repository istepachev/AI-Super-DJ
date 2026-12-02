"""Keep compact exact refusals separately from large geometry objects."""
from collections import OrderedDict
class GeometryResults:
 def __init__(self,maximum=128,maximum_refusals=32768):
  self.maximum=maximum;self.maximum_refusals=maximum_refusals;self.values=OrderedDict();self.refusals=OrderedDict()
 def get(self,key,default=None):
  target=self.refusals if key in self.refusals else self.values
  if key not in target:return default
  target.move_to_end(key);return target[key]
 def __setitem__(self,key,value):
  refusal=value.get('error')is not None;target=self.refusals if refusal else self.values;other=self.values if refusal else self.refusals
  other.pop(key,None);target[key]=value;target.move_to_end(key);limit=self.maximum_refusals if refusal else self.maximum
  while len(target)>limit:target.popitem(last=False)
 def __contains__(self,key):return key in self.values or key in self.refusals
 def __len__(self):return len(self.values)+len(self.refusals)
