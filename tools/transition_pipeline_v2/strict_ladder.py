"""Durable ordered one-attempt ladder. No audio policy or resource guard is changed."""
from pathlib import Path
import json,hashlib,os,time
from copy import deepcopy
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()
class LadderProtocolError(RuntimeError):pass
class OrderedLadder:
 def __init__(self,path,variants,pair,*,build_id):
  self.path=Path(path);self.variants=deepcopy(variants);self.pair=list(pair)
  assert variants and variants[-1]['method']=='native_switch'
  assert [x['rank']for x in variants]==list(range(1,len(variants)+1))
  binding=dict(build_id=build_id,pair=self.pair,catalogue_sha256=digest(variants))
  if self.path.exists():
   self.state=json.loads(self.path.read_text('utf8'))
   if self.state['binding']!=binding:raise LadderProtocolError('Cannot reset or transfer an existing ladder')
  else:
   self.state=dict(schema=1,binding=binding,steps={},native_refusals={},accepted=None,active=None,service_blocked=None,events=[])
   self.save()
 def save(self):
  self.path.parent.mkdir(parents=True,exist_ok=True);p=self.path.with_suffix('.new')
  payload=json.dumps(self.state,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf8')
  with p.open('wb')as f:
   f.write(payload);f.flush();os.fsync(f.fileno())
  __import__('atomic_metadata').replace(p,self.path)
 def event(self,kind,**data):
  self.state['events'].append(dict(event=kind,epoch=time.time(),**data));self.save()
 def next(self):
  if self.state['accepted']is not None:return None
  if self.state['active']or self.state['service_blocked']:raise LadderProtocolError('Resume the same unfinished step before advancing')
  return next((v for v in self.variants if str(v['rank'])not in self.state['steps']),None)
 def require_next(self,rank):
  n=self.next()
  if n is None or n['rank']!=rank:raise LadderProtocolError('Cannot skip an unaccounted earlier step')
  return n
 def skip(self,rank,evidence):
  self.require_next(rank)
  allowed={'exact_geometry','explicit_source_contract','exact_native_refusal','exact_loop_refusal'}
  if evidence.get('kind')not in allowed or not evidence.get('proof_sha256'):
   raise LadderProtocolError('A risk estimate, budget, or missing implementation cannot prove musical ineligibility')
  self.state['steps'][str(rank)]=dict(disposition='precheck_skipped',audio_attempts=0,evidence=evidence)
  self.event('precheck_skipped',rank=rank,evidence=evidence)
 def begin(self,rank,candidate_sha256,precheck,*,native_sha256=None):
  n=self.require_next(rank)
  if str(rank)in self.state.get('suspended_service_attempts',{}):raise LadderProtocolError('Retained source ticket needs same-stage artifact reconciliation; never a second attempt or terminal bypass')
  if precheck.get('candidate_sha256')!=candidate_sha256:raise LadderProtocolError('Precheck belongs to another candidate')
  if precheck.get('hard_ineligible'):raise LadderProtocolError('Hard precheck evidence must be explicitly recorded as a skip')
  if not isinstance(candidate_sha256,str)or len(candidate_sha256)!=64:raise LadderProtocolError('Exact candidate identity required')
  native=self.state['native_refusals'].get(native_sha256)
  if native:
   self.skip(rank,dict(kind='exact_native_refusal',proof_sha256=digest(native),native_sha256=native_sha256,original=native))
   return False
  active=dict(rank=rank,variant_id=n['variant_id'],candidate_sha256=candidate_sha256,native_sha256=native_sha256,precheck=deepcopy(precheck),audio_attempts=1)
  self.state['active']=active;self.event('attempt_started',**active);return True
 def finish(self,outcome,checks,*,seconds,actual_mix_started,actual_source_started=False):
  a=self.state['active']
  if not a:raise LadderProtocolError('No active attempt')
  if outcome not in {'passed','switch_used','native_effect_passed','mix_refused','source_refused','prerequisite_refused'}:raise LadderProtocolError('Service and budget problems are not musical outcomes')
  if outcome=='passed'and(checks.get('passed')is not True or not actual_mix_started):raise LadderProtocolError('Actual applicable final audio checks are required')
  if outcome=='mix_refused'and not actual_mix_started:raise LadderProtocolError('No unheard mix failure')
  row={**a,'disposition':outcome,'seconds':seconds,'actual_mix_started':actual_mix_started,'actual_source_started':actual_source_started,'checks':deepcopy(checks)}
  self.state['steps'][str(a['rank'])]=row
  if outcome=='source_refused'and a['native_sha256']:self.state['native_refusals'][a['native_sha256']]=deepcopy(row)
  if outcome in ('passed','switch_used','native_effect_passed'):
   if checks.get('passed')is not True:raise LadderProtocolError('Applicable final checks must pass')
   if outcome=='switch_used'and a['rank']!=len(self.variants):raise LadderProtocolError('Only the final rank may switch')
   self.state['accepted']=deepcopy(row)
  self.state['active']=None;self.event('attempt_finished',**row)
 def service_failure(self,error,evidence):
  if not self.state['active']:raise LadderProtocolError('A service failure must retain its current context')
  self.state['service_blocked']=dict(error=str(error),evidence=evidence,active=deepcopy(self.state['active']))
  self.event('service_failure',**self.state['service_blocked'])
 def reconcile_service(self,proof):
  # Reconciliation does not free the consumed audio slot or change the candidate.
  if not self.state['service_blocked']or not proof.get('same_candidate')or not proof.get('repair_sha256'):raise LadderProtocolError('Exact retained service reconciliation required')
  self.state['service_blocked']=None;self.event('service_reconciled',proof=proof)
 def terminal_permitted(self):
  last=self.variants[-1]['rank']
  return self.state['accepted']is None and self.state['active']is None and all(str(i)in self.state['steps']for i in range(1,last))

 def supersede_accepted(self,proof):
  if not self.state['accepted']or self.state['active']or not proof.get('changed_effective_dependencies'):
   raise LadderProtocolError('Only a proven dependent-input change may supersede prior acceptance')
  prior=deepcopy(self.state['accepted']);self.state['accepted']=None
  self.event('acceptance_superseded_without_retry',prior=prior,proof=proof)

 def recheck_zero_attempt_prechecks(self,proof):
  if self.state['active']or self.state['accepted']:raise LadderProtocolError('An active or accepted attempt cannot be reset')
  if not proof.get('changed_effective_inputs')or len(proof.get('new_context_sha256',''))!=64:raise LadderProtocolError('Changed exact effective inputs must be witnessed')
  if proof['new_context_sha256']==self.state.get('terminal_precheck_context'):raise LadderProtocolError('Identical prechecks cannot be restarted')
  history=self.state.setdefault('superseded_prechecks',[])
  if len(history)>=3*len(self.variants)+1:raise LadderProtocolError('Finite source/neighbor context-change envelope exhausted; service repair required')
  old={k:deepcopy(v)for k,v in self.state['steps'].items()if v['disposition']=='precheck_skipped'and v.get('audio_attempts')==0}
  history.append(dict(proof=deepcopy(proof),steps=old))
  for k in old:del self.state['steps'][k]
  self.state['terminal_precheck_context']=proof['new_context_sha256']
  self.event('prechecks_superseded_for_changed_effective_inputs',proof=proof,old_precheck_count=len(old),physical_attempts_reset=False)
  return len(old)
