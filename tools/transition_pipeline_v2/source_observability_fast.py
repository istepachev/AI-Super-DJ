"""A necessary condition of the unchanged fallback transient verifier.
Reject only zero source-side isolated peaks, never a key/BPM/music heuristic.
"""
import ast,inspect,hashlib,types,copy
import soundfile as sf
import superdj.sync as sync
from superdj.render import SourceWindowError
EXPECTED_SOURCE_SHA='2e42071aecd20714d48e43d5b244d6a169ee7548c661b5319474add6cbb14569'
def peak_function(rate):
 text=inspect.getsource(sync.transient_drift)
 if hashlib.sha256(text.encode()).hexdigest()!=EXPECTED_SOURCE_SHA:raise RuntimeError('Fallback transient verifier changed; review source-only proof')
 tree=ast.parse(text);node=next(n for n in ast.walk(tree)if isinstance(n,ast.FunctionDef)and n.name=='peak');space=dict(sync.__dict__,sample_rate=rate)
 exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),'original-source-peak','exec'),space)
 return space['peak']
def evaluate(path,warp,rate):
 if any(r['events']for r in warp.get('source_kick_alignment',{}).values()):return {'reject':False,'reason':'kick-template branch uses a different verifier'}
 peak=peak_function(rate);checked=0;roles=[]
 with sf.SoundFile(path)as source:
  if source.samplerate!=rate:raise RuntimeError('Source observability rate mismatch')
  for role in ('head','tail'):
   mapping=warp['input_output_beat_mapping'][role]
   if mapping:roles.append(role)
   for point in mapping[1:-1]:
    _,good=peak(source,point['source_seconds']-warp['trim_start_seconds']);checked+=1
    if good:return {'reject':False,'reason':'at least one source observation; output remains unverified','source_points_checked':checked}
 return {'reject':bool(checked),'roles':roles,'source_points_checked':checked,'isolated_source_points':0,'original_peak_source_sha256':EXPECTED_SOURCE_SHA}
def require(path,warp,rate,identity):
 result=evaluate(path,warp,rate)
 if result['reject']:
  raise SourceWindowError(identity,result['roles'],'Exact fallback transient verifier has no isolated source observation',{'stage':'exact_source_observability_preflight','stretch_not_started':True,'timing_gate_relaxed':False,'necessary_condition':result})
 return result

def install(factory):
 fn=copy.deepcopy(factory.FN)
 class Inject(ast.NodeTransformer):
  count=0
  def visit_Expr(self,n):
   c=n.value
   if self.count==0 and isinstance(c,ast.Call)and isinstance(c.func,ast.Name)and c.func.id=='_run'and c.args and isinstance(c.args[0],ast.List)and c.args[0].elts and isinstance(c.args[0].elts[0],ast.Name)and c.args[0].elts[0].id=='rubberband':
    self.count+=1
    guard=ast.parse("if (head[identity] and head[identity].clock) or (tail[identity] and tail[identity].clock):\n __import__('source_observability_fast').require(clip_input,warp,sample_rate,identity)").body[0]
    return [ast.copy_location(guard,n),n]
   return self.generic_visit(n)
 transformer=Inject();fn=transformer.visit(fn)
 if transformer.count!=1:raise RuntimeError('Frozen first-stretch boundary changed')
 factory.FN=ast.fix_missing_locations(fn)
