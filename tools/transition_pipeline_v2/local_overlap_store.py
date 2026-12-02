"""Retain passed finite montage pieces on identical local audio and clock inputs."""
from pathlib import Path
from copy import deepcopy
from collections import OrderedDict
import hashlib,json,os
import soundfile as sf
from superdj.execution import key_for,stage_fingerprint
from superdj.overlap_identity import dependencies as exact_arrays
from native_store import plain
from echo_store import EchoStore
class LocalOverlapStore(EchoStore):
 def __init__(self,root,session,resolver=None):
  super().__init__(root,session,resolver);self.arrays=OrderedDict()
  import single_mix,adapters_fixed,renderer_factory
  self.engine=hashlib.sha256(stage_fingerprint('overlap').encode()+Path(single_mix.__file__).read_bytes()+Path(adapters_fixed.__file__).read_bytes()+Path(renderer_factory.__file__).read_bytes()+Path(__file__).read_bytes()).hexdigest()
 def local_metadata(self,v,field=None):
  if isinstance(v,dict):return{k:self.local_metadata(x,k)for k,x in v.items()}
  if isinstance(v,(tuple,list)):return[self.local_metadata(x,field)for x in v]
  if isinstance(v,str):
   try:
    p=Path(v)
    if p.suffix.lower()=='.npz':
     actual=Path(self.resolver(v))
     if not actual.is_file():raise RuntimeError('Local source clock template missing')
     return exact_arrays(actual,self.session,self.arrays,field)
    if p.suffix.lower()=='.wav':
     # These are source-analysis pointers, not additional mixer audio inputs.
     # The exact rendered audio/voice regions and native template arrays bind
     # this frozen piece; unrelated PCM beyond those regions is not substituted.
     return {'local_PCM_analysis_reference':field}
   except(ValueError,OSError):pass
  return v
 def signature(self,deps):
  if deps['transition'].get('mode')!='beatmapped_bass_swap' or 'finite_recipe'not in deps:raise RuntimeError('Only explicit finite local recipes can retain a montage piece')
  d={k:v for k,v in deps.items()if k not in('outgoing','incoming')};d['local_montage_engine']=self.engine
  n=deps['transition']['overlap_frames'];rate=deps['sample_rate'];method=deps['finite_recipe']['method']
  for side,role in [('outgoing','tail'),('incoming','head')]:
   c=deps[side];w=c.get('warp')or{};extra=round(.75*rate)if side=='incoming'and method=='instrumental_support'else 0
   audits={}
   for name in ('post_render_transient_audit','post_render_kick_audit'):
    a=w.get(name)or{};audits[name]={k:[r for r in a.get(k,[])if r.get('role')==role]for k in ('measured','unverified')}
   clock=dict(mapping=w.get('input_output_beat_mapping',{}).get(role),source=w.get('source_kick_alignment',{}).get(role),fine=w.get('fine_attack_timing',{}).get(role),audits=audits,engine=w.get('rubberband_engine'),options=w.get('rubberband_options'),native_attack_preservation=w.get('native_attack_preservation'))
   d[side]=dict(id=c['id'],original_source_sha256=self.session.digest(c['source_path']),gain_db=c.get('gain_db'),audio_region=self.region(c['audio_path'],n+extra,role,c['output_frames']),voice_region=self.region(c.get('aligned_vocal_path'),n+extra,role,c['output_frames']),clock=self.local_metadata(clock))
  return key_for(d)
 def accept(self,sig,value,input_deps=None,**proof):
  if input_deps is None:raise RuntimeError('Frozen montage needs its original input transition')
  path=self.resolver(value['path']);h=hashlib.sha256();frames=0
  with sf.SoundFile(path)as f:
   for block in f.blocks(blocksize=262144,dtype='float32',always_2d=True):h.update(block.tobytes(order='C'));frames+=len(block)
  if h.hexdigest()!=value['pcm_sha256']or frames!=value['transition']['overlap_frames']:raise RuntimeError('Passed montage PCM readback mismatch')
  t=value['transition']
  if t.get('quality_gate',{}).get('passed')is not True or t.get('blended_front_audit',{}).get('executed')is not True:raise RuntimeError('No original finite mix quality/front pass')
  item=dict(value=plain(value),input_transition=plain(input_deps['transition']),file_sha256=self.session.digest(value['path']),original_passed_input_proof=proof,exact_pcm_readback_verified=True,frozen_verified_montage_piece=True)
  p=self.root/(sig+'.json');temp=p.with_suffix('.new')
  with temp.open('w',encoding='utf8')as f:json.dump(item,f,ensure_ascii=False,indent=2);f.flush();os.fsync(f.fileno())
  temp.replace(p)
 def get(self,sig,deps):
  p=self.root/(sig+'.json')
  if not p.exists():return None
  item=json.loads(p.read_text('utf8'));value=deepcopy(item['value']);path=self.resolver(value['path'])
  if not Path(path).is_file()or self.session.digest(value['path'])!=item['file_sha256']:raise RuntimeError('Passed montage artifact changed')
  t=deepcopy(deps['transition']);original=item['input_transition']
  for k,v in value['transition'].items():
   if k not in original or v!=original[k]:t[k]=v
  value['transition']=t;return value
