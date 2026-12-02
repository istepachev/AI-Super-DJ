"""Disjoint plan/refresh timings, with separate nested selection intervals."""
from pathlib import Path
import functools,time,json,os

def install(cls,root):
 if getattr(cls,'_completion_timing_installed',False):return
 path=Path(root)/'SEARCH_PHASE_TIMINGS.jsonl'
 for name in('_plan_initial','refresh_terminal_prechecks','_select'):
  fn=getattr(cls,name)
  def make(fn,name):
   @functools.wraps(fn)
   def timed(self,*args,**kwargs):
    began=time.monotonic();epoch=time.time();error=None;before=getattr(self,'actual_groups',0)
    try:return fn(self,*args,**kwargs)
    except BaseException as e:error=type(e).__name__;raise
    finally:
     row=dict(phase=name,started_epoch=epoch,seconds=time.monotonic()-began,nested=name=='_select',error_type=error,physical_stages_before=before,physical_stages_after=getattr(self,'actual_groups',0))
     with path.open('a',encoding='utf8')as f:json.dump(row,f);f.write('\n');f.flush();os.fsync(f.fileno())
   return timed
  setattr(cls,name,make(fn,name))
 cls._completion_timing_installed=True
