"""Reject optional source candidates before CUE/separation when the unchanged grid gate already cannot admit them."""
import ast,copy,hashlib,inspect
import superdj.analysis as original
class EarlySourceIneligible(Exception):
 def __init__(self,evidence):super().__init__('Optional source has no supported four-beat grid under the existing threshold');self.evidence=evidence

def check(diagnostics,grid_info,beats,downbeats,options):
 confidence=round(float(diagnostics['confidence']),4);meter=diagnostics.get('meter')
 if confidence>=.75 and meter==4 and len(downbeats)and diagnostics.get('bpm'):return
 raise EarlySourceIneligible(dict(source_sha256=options['source_sha256'],analysis_options=copy.deepcopy(options),grid_confidence=confidence,meter=meter,bpm=diagnostics.get('bpm'),beats=beats.tolist(),downbeats=downbeats.tolist(),grid_info=copy.deepcopy(grid_info),diagnostics=copy.deepcopy(diagnostics),cue_model_not_run=True,separation_not_run=True,quality_threshold_changed=False))

def function():
 text=inspect.getsource(original.analyze_track);tree=ast.parse(text);fn=tree.body[0]
 class Inject(ast.NodeTransformer):
  count=0
  def visit_Assign(self,n):
   if any(isinstance(t,ast.Name)and t.id=='rms'for t in n.targets):
    self.count+=1;call=ast.parse('early_grid_gate(diagnostics,grid_info,beats,downbeats,options)').body[0];return[ast.copy_location(call,n),n]
   return self.generic_visit(n)
 t=Inject();fn=t.visit(fn)
 if t.count!=1:raise RuntimeError('Source-grid pre-CUE boundary changed')
 namespace=dict(original.__dict__,early_grid_gate=check);exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),original.__file__+'#early-optional-grid','exec'),namespace)
 return namespace['analyze_track']
