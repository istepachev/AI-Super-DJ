"""Recognize the original strict paired-attack refusal, never arbitrary errors."""
import math
from superdj.transition_quality import TransitionFailure
def recognized(error,pair,node):
 if not isinstance(error,TransitionFailure)or tuple(pair)!=(error.outgoing,error.incoming):return False
 if node.get('method')=='native_switch'or not node.get('bars'):return False
 if not isinstance(error.__cause__,ValueError):return False
 report=error.evidence.get('paired_attack_audit')if isinstance(error.evidence,dict)else None
 if not isinstance(report,dict)or report.get('tolerance_seconds')!=.003 or report.get('acoustic_tolerance_increased')is not False:return False
 if report.get('measurement')!='rendered primary attack coincidence between decks; maximum over shared measured events':return False
 events=report.get('events');maximum=report.get('maximum_pair_error_seconds');sides=report.get('maximum_individual_clock_error_seconds')
 if not isinstance(events,list)or not events or not isinstance(maximum,(int,float))or not math.isfinite(maximum)or maximum<=.003:return False
 if not isinstance(sides,list)or len(sides)!=2 or any(not isinstance(x,(int,float))or not math.isfinite(x)or x<0 or x>.003+1e-12 for x in sides):return False
 beats=[];values=[]
 for event in events:
  if not isinstance(event,dict)or type(event.get('beat'))is not int or event['beat']<=0:return False
  value=event.get('error_seconds')
  if not isinstance(value,(int,float))or not math.isfinite(value):return False
  beats.append(event['beat']);values.append(abs(value))
 return len(set(beats))==len(events)==report.get('verified_common_beats')and abs(max(values)-maximum)<=1e-12 and maximum<=sum(sides)+1e-12
