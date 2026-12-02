"""Classify explicit unchanged source-timing failures, never service errors."""
import math

def recognized_refusal(evidence,identity):
 if not identity or evidence.get('stage')!='source-only timing preflight' or evidence.get('stretch_not_started')is not True:return False
 if evidence.get('failed_track')!=identity or evidence.get('failed_role')not in ('head','tail'):return False
 point=evidence.get('source_timing_evidence',{})
 if point.get('passed')is False:return True
 if not isinstance(point.get('beat'),int)or not isinstance(point.get('source_seconds'),(int,float)):return False
 for name in ('native_mixture_reference','native_estimated_percussion_reference'):
  row=point.get(name,{})
  delay=row.get('delay_seconds');correlation=row.get('correlation')
  if row.get('recognized')is True and isinstance(delay,(int,float))and math.isfinite(delay)and abs(delay)>.003 and isinstance(correlation,(int,float))and math.isfinite(correlation)and correlation>=.90:return True
 return False
