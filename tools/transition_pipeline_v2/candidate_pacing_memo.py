"""Cache exact candidate-only pacing refusals; whole-plan geometry stays unchanged."""
from collections import OrderedDict
MESSAGES={'CUE chapter requires another boundary within original 3–4 minute pacing','Incoming CUE leaves insufficient chapter capacity with its existing outgoing clock; choose an earlier entrance'}
def lookup(search,key):
 if not getattr(search,'_inside_pacing_candidate',False):return
 search._last_pacing_geometry_key=key
 cache=getattr(search,'_candidate_pacing_refusals',None)
 if cache is not None and key in cache:
  cache.move_to_end(key)
  search._pacing_refusal_hits=getattr(search,'_pacing_refusal_hits',0)+1
  raise ValueError(cache[key])
def run(search,function,*args,**kwargs):
 previous=getattr(search,'_inside_pacing_candidate',False);last=getattr(search,'_last_pacing_geometry_key',None)
 search._inside_pacing_candidate=True;search._last_pacing_geometry_key=None
 try:return function(*args,**kwargs)
 except ValueError as error:
  key=search._last_pacing_geometry_key
  if key is not None and str(error)in MESSAGES:
   if not hasattr(search,'_candidate_pacing_refusals'):search._candidate_pacing_refusals=OrderedDict()
   cache=search._candidate_pacing_refusals;cache[key]=str(error);cache.move_to_end(key)
   while len(cache)>32768:cache.popitem(last=False)
  raise
 finally:search._inside_pacing_candidate=previous;search._last_pacing_geometry_key=last
