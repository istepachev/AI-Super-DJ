"""Within-build reuse of exact native-deck physical work, never old mix outputs."""
from pathlib import Path
from copy import deepcopy
import json,dataclasses,hashlib,os,re,time
import numpy as np
from superdj.execution import key_for
from superdj.render import SourceWindowError
# These fields describe only the subsequent mixer, not native deck production.
MIX_ONLY={'mid_energy_mode','mid_handoff_bars','bass_handoff_beats','handoff_windows','whole_spectrum_handoff','difficult_transition'}
def plain(v):
 if dataclasses.is_dataclass(v):return plain(dataclasses.asdict(v))
 if isinstance(v,dict):return {str(k):plain(x)for k,x in v.items()}
 if isinstance(v,(list,tuple)):return [plain(x)for x in v]
 if isinstance(v,np.ndarray):return v.tolist()
 if isinstance(v,np.generic):return v.item()
 if isinstance(v,Path):return str(v)
 return v
def physical_signature(deps,session,*,legacy=False,terminal_projection=True):
 d=dict(deps);d['unchanged_native_stage_engine']=session.objects.engine_for('clip')
 for side in('previous','next'):
  e=d.get(side)
  if e:
   d[side]={k:v for k,v in e.items()if k not in MIX_ONLY}
   if not legacy and terminal_projection and e.get('mode')=='bar_tempo_reset':
    projected=__import__('terminal_native_projection').project(d[side],side,deps)
    if projected is not None:
     d[side]=projected;continue
   if not legacy and not d.get('head')and not d.get('tail')and e.get('mode')=='bar_tempo_reset':
    # validated_raw_switch_metadata: this raw source copy reads neither the
    # neighbouring permission hash nor a shared clock. Validate CURRENT cut
    # authorization first; every CUE, reset window, source byte, section and
    # render control still binds. The original lease/registry gates remain.
    import renderer_factory
    pair=(e['from'],e['to']);authority=e.get('native_switch_authority_sha256')
    if not authority or renderer_factory.TERMINAL_AUTH.get(pair)!=authority:
     raise RuntimeError('Current raw-deck cut authorization is invalid')
    d[side]={k:v for k,v in d[side].items()if k!='native_switch_authority_sha256'}
   if not legacy and e.get('mode')=='beatmapped_bass_swap':
    # prepare_clip reads only mode/overlap_frames for ordinary neighbours.
    # Own exact head/tail clocks, source, section, backend and all controls remain.
    d[side]={k:v for k,v in d[side].items()if k in ('from','to','mode','overlap_frames','beats','tempo_technique','shared_clock')}
 p=d.get('prepared',{});p=p if isinstance(p,dict)else {'path':p}
 d['actual_prepared_file_sha256']={k:session.digest(v)for k,v in p.items()if k in('path','vocal_path','drum_path')and v}
 return key_for(d)
class NativeStore:
 def __init__(self,root,session):
  self.root=Path(root);self.root.mkdir(exist_ok=True);self.session=session;self.success={};self.failures={};self.last_used={};self.last_checked={}
  # Receipts contain only this build's exact native outputs. File content is
  # revalidated by get(), after canonical byte restoration and before reuse.
  for receipt in self.root.glob('*.json'):
   name=receipt.name;refused=name.endswith('.refused.json');sig=name[:-13]if refused else receipt.stem
   if len(sig)!=64 or any(c not in '0123456789abcdef'for c in sig):raise RuntimeError('Invalid native receipt name')
   item=json.loads(receipt.read_text('utf8'))
   if refused:
    if item.get('physical_signature')!=sig:raise RuntimeError('Native refusal signature mismatch')
    self.failures[sig]=item
   else:
    if not isinstance(item.get('files'),dict)or not item['files']:raise RuntimeError('Native receipt has no file witnesses')
    self.success[sig]=item

  usage=self.root.parent/'NATIVE_LAST_USED.json'
  if usage.exists():
   document=json.loads(usage.read_text('utf8'));assert document['schema']in('last-actually-used-native.v1','last-actually-used-native.v2')
   if document['schema']=='last-actually-used-native.v1':
    for identity,row in document['sources'].items():
     sig=row['signature'];receipt=self.root/(sig+'.json');assert sig in self.success and self.success[sig]['value']['clip']['id']==identity and hashlib.sha256(receipt.read_bytes()).hexdigest()==row['receipt_sha256']
    # Re-observe v1 entries at the actual result boundary; no audio is repeated.
   else:self.last_used=document['sources']
 def remember(self,sig,item):
  identity=item['value']['clip']['id'];self.last_checked[identity]=(sig,item)
  self.remember_value(identity,item['value'],known_files=item['files'])
 def remember_value(self,identity,value,known_files=None):
  clip=value['clip'];assert clip['id']==identity
  output_key=hashlib.sha256(str((clip['audio_path'],clip.get('aligned_vocal_path'),clip['output_frames'])).encode()).hexdigest()
  if self.last_used.get(identity,{}).get('active_output_key')==output_key:return
  import result_archive as archive
  guard=getattr(archive,'verify_current_use',None)
  if guard is not None and guard()is False:return
  files=known_files if known_files is not None else self._files(value)
  if not files:raise RuntimeError('Acknowledged native result has no file witnesses')
  claim=getattr(archive,'claim_active',None)
  if claim is not None:
   for p in files:claim(p)
  self.last_used[identity]=dict(active_output_key=output_key,files=files)
  path=self.root.parent/'NATIVE_LAST_USED.json';temporary=path.with_suffix('.new')
  with temporary.open('w',encoding='utf8')as f:json.dump(dict(schema='last-actually-used-native.v2',sources=self.last_used),f,ensure_ascii=False);f.flush();os.fsync(f.fileno())
  __import__('atomic_metadata').replace(temporary,path)
 def _files(self,value):
  files={};stack=[value];visited=0
  while stack:
   x=stack.pop();visited+=1
   if visited>500000:raise RuntimeError('Native output metadata bound exceeded')
   if isinstance(x,dict):stack.extend(x.values())
   elif isinstance(x,(list,tuple)):stack.extend(x)
   elif isinstance(x,str):
    try:
     p=Path(x)
     if p.suffix.lower()in('.wav','.npz')and(p.is_file()or __import__('preserved_native_storage').managed(p)):files[str(p)]=self.session.digest(p)
    except(OSError,ValueError):pass
  return files
 def valid(self,item):
  from result_archive import ensure
  def exact(p,h):
   if __import__('preserved_native_storage').managed(p):
    # Complete WAV was verified at archive creation; the current digest
    # strictly rechecks that archive, or the present raw byte identity.
    return self.session.digest(p)==h
   return ensure(p,self.session).is_file()and self.session.digest(p)==h
  return all(exact(p,h)for p,h in item['files'].items())
 def get(self,sig):
  if sig in self.failures:
   e=self.failures[sig]
   raise SourceWindowError(e['identity'],e['roles'],e['reason'],{**e['evidence'],'exact_native_failure_replayed':True,'physical_signature':sig})
  item=self.success.get(sig)
  if item is not None:
   retired=__import__('sealed_draft_index').files(self.root.parent)
   if any(retired.get(p)==h for p,h in item['files'].items()):
    from superdj_rebuild.errors import ServiceBlocked
    raise ServiceBlocked('Unexpected obsolete sealed native context requested; never repeat its DSP or count as a mixing refusal',producer_started=False)
   if not self.valid(item):raise RuntimeError('A retained accepted native artifact changed')
   self.remember(sig,item)
   return deepcopy(item['value'])
  return None
 def accept(self,sig,value):
  item=dict(value=deepcopy(value),files=self._files(value))
  if not item['files']:raise RuntimeError('Native acceptance requires actual output files')
  self.success[sig]=item
  (self.root/(sig+'.json')).write_text(json.dumps(plain(item),ensure_ascii=False,indent=2),encoding='utf8')
  self.remember(sig,item)
 def refuse(self,sig,error):
  e=dict(identity=error.identity,roles=error.roles,reason=str(error).removeprefix(error.identity+': '),evidence=plain(error.evidence),physical_signature=sig)
  self.failures[sig]=e
  (self.root/(sig+'.refused.json')).write_text(json.dumps(e,ensure_ascii=False,indent=2),encoding='utf8')

 def release_closed_temporaries(self,directory,identity,*,refused=False):
  """Release this producer's closed raw copies after a durable final receipt."""
  directory=Path(directory).resolve();work=self.session.work.resolve()
  if not directory.is_relative_to(work):raise RuntimeError('Native cleanup outside current owned session')
  marker=json.loads((work/'.superdj-run.json').read_text('utf8'))
  if marker.get('schema')!='superdj-temporary-v1' or marker.get('pid')!=os.getpid():raise RuntimeError('Native cleanup owner mismatch')
  from postpremix_release import witness
  keep={str(Path(p).resolve())for item in self.success.values()for p in item['files']}
  allowed={'input','decoded','acoustic-best','exact','uncompensated'}
  if refused:allowed.add('warped')
  prefix='track-'+str(identity).zfill(2)+'-'
  for p in directory.glob(prefix+'*.wav'):
   if p.stem[len(prefix):]not in allowed or str(p.resolve())in keep:continue
   try:proof=witness(p)
   except(OSError,PermissionError):continue
   row=dict(utc_epoch=time.time(),owner_pid=os.getpid(),source_slot=identity,receipt_already_durable=True,refused=refused,proof=proof)
   with (self.root/'closed_temporary_release.jsonl').open('a',encoding='utf8')as f:
    f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
   st=p.stat()
   if [st.st_size,st.st_mtime_ns,st.st_dev,st.st_ino]!=proof['stat']:raise RuntimeError('Closed temporary changed after witness')
   p.unlink()

class NumericClockStore:
 """Exact numeric source measurements; no PCM and no broad audio cache."""
 def __init__(self,root,session):
  self.root=Path(root);self.root.mkdir(exist_ok=True);self.session=session;self.hits=0;self.produced=0
 def get_or_produce(self,deps,producer):
  binding=dict(dependencies=plain(deps),source_sha256=self.session.digest(deps['path']),engine=self.session.objects.engine_for('native_clock'))
  digest=lambda v:hashlib.sha256(json.dumps(plain(v),sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
  sig=digest(binding);p=self.root/(sig+'.json')
  if p.exists():
   item=json.loads(p.read_text('utf8'))
   if item['binding']!=binding or digest(item['value'])!=item['value_sha256']:raise RuntimeError('Retained CUE measurement integrity mismatch')
   self.hits+=1;return deepcopy(item['value'])
  value=plain(producer());item=dict(binding=binding,value=value,value_sha256=digest(value))
  temp=p.with_suffix('.new')
  with temp.open('w',encoding='utf8')as f:
   json.dump(item,f,ensure_ascii=False,allow_nan=False);f.flush();os.fsync(f.fileno())
  temp.replace(p);self.produced+=1
  return deepcopy(value)
