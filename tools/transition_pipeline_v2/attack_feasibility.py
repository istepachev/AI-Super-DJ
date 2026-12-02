"""Necessary conditions of the pinned acoustic/coverage verifiers before DSP.

This is an upper bound on what the current verifier can recognize, not a
classifier of music or an estimate of subjective mix quality. A pass is unknown.
"""
import ast,copy,hashlib,inspect,math
from pathlib import Path
import numpy as np
import soundfile as sf
from superdj import kick_grid,transition_quality
from superdj.render import SourceWindowError
from superdj.transition_quality import TransitionFailure
from superdj.source_observability import required_bass_views
from source_observability_fast import peak_function
PINS={
 'rendered_attack_audit':'2f2bfa8b67269062ad9d8ba7157f46afe02f9533388aa4ee7d92d296637cdde6',
 'validate_overlap_attacks':'cf82f4f53d2e547d84dc7bdafd0ad23e37446b40250ff6b0ce5ab9f1eff70941',
 'reliability':'6d103f18355175eafdba702207dc9201bd6f359ad0f28ec6e8a79dd98a668d6f'}
class PairCeilingFailure(Exception):
 # Deliberately NOT a TransitionFailure/SourceWindowError: the stock native
 # index must not cache a pair-dependent refusal as a source-only ban.
 def __init__(self,outgoing,incoming,reason,evidence):
  super().__init__(reason);self.outgoing=outgoing;self.incoming=incoming;self.reason=reason;self.evidence=evidence
_CHECKED=False

def verify_contract():
 global _CHECKED
 if _CHECKED:return
 for name,digest in PINS.items():
  fn=getattr(kick_grid,name,None)or getattr(transition_quality,name)
  if hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()!=digest:
   raise RuntimeError('Acoustic verifier changed; predictive proof must be reviewed: '+name)
 _CHECKED=True

def _beats(points):
 values=set()
 for p in points:
  v=p['beat']
  if isinstance(v,bool)or not isinstance(v,(int,np.integer))or v<1:
   raise RuntimeError('Malformed source beat identity; cannot make a musical refusal')
  values.add(int(v))
 return values

def source_ceiling(warp,rate,*,path=None):
 """Return all beats that could possibly enter the unchanged output audit."""
 verify_contract()
 mapping=warp['input_output_beat_mapping'];sources=warp.get('source_kick_alignment',{})
 use_kicks=any(s['events']for s in sources.values())
 report={'branch':'kick_templates'if use_kicks else'isolated_peaks','roles':{},
         'claim':'optimistic observation ceiling; no backend prediction is a hard veto'}
 if use_kicks:
  for role in ('head','tail'):
   events=sources.get(role,{}).get('events',[])
   possible=_beats(events);universe=_beats(mapping[role][1:-1])|possible
   report['roles'][role]={'possible_beats':sorted(possible),'universe_beats':sorted(universe),
                          'observations':len(events),'complete':True}
 else:
  peak=peak_function(rate)
  with sf.SoundFile(path)if path is not None else _NoFile()as source:
   if source is not None and source.samplerate!=rate:raise RuntimeError('Source rate changed before prediction')
   for role in ('head','tail'):
    points=mapping[role][1:-1];universe=set(range(1,len(points)+1));possible=[];positions=[];compatible=[];incompatible=[]
    for i,point in enumerate(points,1):
     if source is None:break
     centre=point['source_seconds']-warp['trim_start_seconds'];actual,good=peak(source,centre)
     if good:possible.append(i)
     local_rate=(mapping[role][i+1]['source_seconds']-mapping[role][i-1]['source_seconds'])/(mapping[role][i+1]['output_seconds']-mapping[role][i-1]['output_seconds'])
     if not math.isfinite(local_rate)or local_rate<=0:raise RuntimeError('Invalid fallback local tempo')
     offset=(actual-centre)/local_rate
     # Native audit requires |actual-expected|<=3ms, while the paired audit
     # requires |actual-grid|<=3ms. Disjoint intervals cannot both pass,
     # regardless of the backend. Corrections change anchors, not these targets.
     slack=32*np.finfo(float).eps*max(1.,abs(point['output_seconds']),abs(point['output_seconds']+offset))
     feasible=abs(offset)<=.006+slack
     if good:(compatible if feasible else incompatible).append(i)
     positions.append({'beat':i,'source_seconds':actual+warp['trim_start_seconds'],'source_isolated':good,
        'mapped_source_offset_seconds':offset,'native_expected_output_seconds':point['output_seconds']+offset,
        'shared_grid_output_seconds':point['output_seconds'],'native_and_grid_targets_intersect':feasible})
    report['roles'][role]={'possible_beats':possible if source is not None else None,
        'universe_beats':sorted(universe),'observations':len(points),'complete':source is not None,
        'source_peak_positions':positions,'shared_grid_compatible_beats':compatible if source is not None else None,'disjoint_native_grid_targets':incompatible}
 return report

class _NoFile:
 def __enter__(self):return None
 def __exit__(self,*a):return False

def required_role_checks(ceiling,edges):
 """Counts required by BOTH the paired and the whole-window coverage gates."""
 failures=[]
 for role,edge in edges.items():
  if not edge or edge.get('tempo_technique')!='shared_phase_sync':continue
  count=edge['beats'];r=ceiling['roles'][role]
  if isinstance(count,bool)or not isinstance(count,int)or count<4:raise RuntimeError('Invalid shared beat count')
  if not r['complete']:continue
  eligible=r.get('shared_grid_compatible_beats',r['possible_beats'])
  n=len(eligible);total=len(r['universe_beats'])
  direct=min(8,count-1)
  # The sparse paired route also needs at least eight attacks on EACH deck.
  coverage=max(8,math.ceil(.25*total))if total>=32 else 0
  minimum=max(direct,coverage)
  if n<minimum:
   failures.append({'role':role,'available_upper_bound':n,'required_minimum':minimum,
       'paired_minimum':direct,'coverage_minimum':coverage,'universe_beats':total,
       'possible_beats':eligible,'disjoint_native_grid_targets':r.get('disjoint_native_grid_targets',[]),'edge':[edge['from'],edge['to']],
       'reason':'even perfect output recognition cannot pass the unchanged count/coverage gate'})
 return failures

def optimistic_clip(identity,warp,role,possible,universe):
 """All source-supported beats, every view, exactly on time: a best case only."""
 sources=warp.get('source_kick_alignment',{});source=sources.get(role,{})
 # Invalid certification is a service/integrity error, never a preflight veto.
 required_bass_views(source)
 points={p['beat']:p['output_seconds']for p in warp['input_output_beat_mapping'][role][1:-1]}
 points.update({e['beat']:e['output_seconds']for e in source.get('events',[])})
 rows=[]
 for beat in possible:
  t=float(points[beat])
  if not math.isfinite(t):raise RuntimeError('Nonfinite source timing evidence')
  for view in ('primary','bass_body','initial_front','estimated_primary','estimated_bass'):
   rows.append(dict(role=role,beat=beat,view=view,expected_seconds=t,observed_seconds=t,
                    grid_output_seconds=t,delay_seconds=0.))
 pending=[dict(role=role,beat=b,reason='source recognition impossible for this verifier')for b in set(universe)-set(possible)]
 return {'id':identity,'warp':{'source_kick_alignment':copy.deepcopy(sources),
   'post_render_transient_audit':{'final':{'measured':rows,'unverified':pending}}}}

def pair_ceiling(previous_clip,identity,warp,ceiling,edge):
 """Exact outgoing PCM evidence + best imaginable incoming output.

Incoming zero error is sufficient as a permissive oracle: if outgoing errors
are within 3ms, zero never worsens the pair maximum beyond that bound. If the
sparse route is needed, outgoing must already be within the original 1.5ms.
"""
 if not previous_clip or not edge or edge.get('tempo_technique')!='shared_phase_sync':return {'reject':False,'applicable':False}
 r=ceiling['roles']['head']
 if not r['complete']:return {'reject':False,'applicable':False,'reason':'source ceiling unavailable'}
 if previous_clip['id']!=edge['from']or identity!=edge['to']:raise RuntimeError('Previous timed clip belongs to another transition')
 possible=r.get('shared_grid_compatible_beats',r['possible_beats'])
 optimistic=optimistic_clip(identity,warp,'head',possible,r['universe_beats'])
 # Validate certification before catching only the original acoustic ValueError.
 required_bass_views((previous_clip.get('warp')or{}).get('source_kick_alignment',{}).get('tail',{}))
 try:
  kick_grid.validate_overlap_attacks([copy.deepcopy(previous_clip),optimistic],[copy.deepcopy(edge)])
 except ValueError as error:
  return {'reject':True,'applicable':True,'reason':str(error),'incoming_is_optimistic':True,
          'incoming_possible_beats':r['possible_beats'],'original_evidence':getattr(error,'evidence',{})}
 coverage=transition_quality.reliability([previous_clip,optimistic],edge)
 return {'reject':not coverage['passed'],'applicable':True,'coverage':coverage,'incoming_is_optimistic':True}

def project_attacks(warp,rate):
 """Map real source attacks through refined, piecewise tempo anchors.

These are predictions. Rubber Band may displace/compensate transients, so no
predicted millisecond error is ever used as a certified impossibility.
"""
 anchors=warp.get('anchors',[])
 if len(anchors)<2:return {'available':False,'hard_veto':False}
 x=np.asarray([p['source_frame']for p in anchors],dtype=float)
 y=np.asarray([p['output_frame']for p in anchors],dtype=float)
 if not np.isfinite(x).all()or not np.isfinite(y).all()or np.any(np.diff(x)<=0)or np.any(np.diff(y)<=0):
  raise RuntimeError('Invalid refined tempo map')
 rows=[]
 for role,source in warp.get('source_kick_alignment',{}).items():
  for event in source.get('events',[]):
   at=(event['source_seconds']-warp['trim_start_seconds'])*rate
   if not x[0]<=at<=x[-1]:raise RuntimeError('Source attack lies outside its declared tempo map')
   predicted=float(np.interp(at,x,y)/rate);target=float(event['output_seconds'])
   rows.append(dict(role=role,beat=event['beat'],source_seconds=event['source_seconds'],
       predicted_output_seconds=predicted,target_output_seconds=target,predicted_grid_error_seconds=predicted-target))
 return {'available':True,'hard_veto':False,'events':rows,
   'maximum_predicted_error_seconds':max((abs(e['predicted_grid_error_seconds'])for e in rows),default=None),
   'reason':'backend displacement is not bounded by map arithmetic; actual PCM audit remains required'}

def require(path,warp,rate,identity,*,previous=None,next_edge=None,previous_clip=None):
 ceiling=source_ceiling(warp,rate,path=path)
 failures=required_role_checks(ceiling,{'head':previous,'tail':next_edge})
 if failures:
  # One role owns this source failure. The other edge must not be blamed.
  first=failures[0]
  raise SourceWindowError(identity,[first['role']],'Source observation ceiling is below the mandatory acoustic coverage',
    {'stage':'exact_source_ceiling_preflight','stretch_not_started':True,'timing_gate_relaxed':False,
     'necessary_condition':first,'all_source_ceiling_failures':failures,'ceiling':ceiling})
 pair=pair_ceiling(previous_clip,identity,warp,ceiling,previous)
 if pair['reject']:
  raise PairCeilingFailure(previous['from'],previous['to'],'Even optimistic incoming attacks cannot pass the original paired gate',
    evidence={'stage':'prestretch_pair_ceiling','stretch_not_started':True,'timing_gate_relaxed':False,
      'pair_ceiling':pair,'failed_track':identity,'failed_roles':['head'],'native_failure_cache_allowed':False})
 # Keep V1's necessary no-source-observation check for other clocked contexts.
 known=[r for r in ceiling['roles'].values()if r['complete']]
 if len(known)==2 and sum(r['observations']for r in known)>0 and not any(r['possible_beats']for r in known):
  roles=[role for role,r in ceiling['roles'].items()if r['observations']]
  raise SourceWindowError(identity,roles,'Exact transient verifier has no possible source observation',
    {'stage':'exact_source_ceiling_preflight','stretch_not_started':True,'ceiling':ceiling})
 __import__('live_headroom').ensure(64*int(warp['output_frames']),stage='before_native_output')
 __import__('task_storage').reserve_native_output(warp['output_frames'],rate)
 result={'ceiling':ceiling,'pair':pair,'projection':project_attacks(warp,rate),'reject':False}
 warp['pre_stretch_feasibility']=copy.deepcopy(result)
 return result

def install(factory):
 """Run after supported native-clock recovery, before mixture references/DSP."""
 fn=copy.deepcopy(factory.FN);prepare=next(n for n in fn.body if isinstance(n,ast.FunctionDef)and n.name=='prepare_clip')
 prepare.args.args.append(ast.arg(arg='previous_clip'));prepare.args.defaults.append(ast.Constant(None))
 class Inject(ast.NodeTransformer):
  count=0;calls=0
  def visit_ImportFrom(self,n):
   if n.module=='attack_references'and any(a.name=='retain_mixture_references'for a in n.names):
    self.count+=1
    code="__import__('attack_feasibility').require(clip_input,warp,sample_rate,identity,previous=transition_inputs[position-1]if position else None,next_edge=transition_inputs[position]if position<len(transition_inputs)else None,previous_clip=previous_clip)"
    return[ast.copy_location(ast.parse(code).body[0],n),n]
   return n
  def visit_Call(self,n):
   if isinstance(n.func,ast.Name)and n.func.id=='prepare_clip':
    if len(n.args)!=2 or n.keywords:raise RuntimeError('Frozen source producer signature changed')
    self.calls+=1
    n.keywords.append(ast.keyword(arg='previous_clip',value=ast.parse('clips[position-1]if position and len(clips)>=position else None',mode='eval').body))
   return self.generic_visit(n)
 t=Inject();fn=t.visit(fn)
 if(t.count,t.calls)!=(1,1):raise RuntimeError('Frozen pre-reference boundary changed')
 factory.FN=ast.fix_missing_locations(fn)
