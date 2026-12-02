from pathlib import Path
import hashlib
from source_context import native_source_key,modifies_source
from source_preflight import recognized_refusal

def match(search,plan,rows,files,pair,node,controls):
 if not node['bars'] or node['method']=='native_switch':return None
 keys={}
 for advice in search.bad_nominal:
  identity=advice.get('failed_source');role=advice.get('failed_role')
  if tuple(advice['pair'])!=pair or advice['bars']!=node['bars'] or not advice.get('source_only_binding'):continue
  if role not in ('head','tail') or identity!=pair[0 if role=='tail'else 1]:continue
  if modifies_source(node,pair,identity,files[identity]):continue
  cue=plan['sections'][identity]['end'if role=='tail'else'start']
  if cue!=advice.get('source_only_cue'):continue
  if identity not in keys:keys[identity]=native_source_key(plan,rows,files,pair,identity,role,node['bars'],controls,search.index.session.digest)
  if keys[identity]!=advice['source_only_binding']:continue
  signature=advice.get('native_signature')
  if not isinstance(signature,str)or len(signature)!=64 or any(c not in '0123456789abcdef'for c in signature):raise RuntimeError('Malformed retained source refusal identity')
  receipt=search.root/'native_deck_receipts'/(signature+'.refused.json')
  import json
  original=json.loads(receipt.read_text('utf8'));evidence=original['evidence']
  if original['identity']!=identity or original['physical_signature']!=signature:raise RuntimeError('Retained source refusal mismatch')
  valid=recognized_refusal(evidence,identity)or(evidence.get('stage')=='exact_source_ceiling_preflight'and evidence.get('stretch_not_started')is True)
  if not valid:raise RuntimeError('A source-only CUE exclusion lacks the original structured preflight proof')
  return dict(kind='exact_own_source_CUE_refusal',source_id=identity,failed_role=role,source_CUE=cue,bars=node['bars'],source_context_sha256=keys[identity],original_native_signature=signature,original_refusal_receipt=str(receipt),original_refusal_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest(),reason='Same own PCM, clock, CUE and verifier already refused before stretching; another deck effect cannot repair it',actual_audio_started=False,all_original_resource_and_ownership_checks_retained=True)
 return None
