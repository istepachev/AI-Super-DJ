"""Restore only exact same-build numeric warp audit records before native DSP."""
from pathlib import Path
import json,hashlib,os

def restore(root,index):
 root=Path(root);manifest_path=root/'retained_failure/PRESERVATION.json'
 if not manifest_path.exists():
  if(root/'REQUIRED_PREFLIGHT_RESUME.json').exists():raise RuntimeError('Required retained preflight manifest is missing; no silent restart')
  report=dict(restored_numeric_warp_audits=0,unavailable_dormant_records=0,keys=[],audio_processed=False,scope=index.scope,reason='fresh build has no interrupted source stage')
  (root/'RESTORED_NUMERIC_PREFLIGHTS.json').write_text(json.dumps(report,indent=2),'utf8')
  return report
 manifest=json.loads(manifest_path.read_text('utf8'));count=0;skipped=0;keys=[]
 for entry in manifest['roots']:
  prior=Path(entry['original'])/'render-index-metadata'/index.temporary_root.name
  if not prior.is_dir():continue
  files=sorted(prior.glob('result-*.json'),key=lambda p:p.stat().st_mtime_ns)
  for path in files:
   doc=json.loads(path.read_text('utf8'));item=doc['value'];value=item.get('value',{})
   if not isinstance(value,dict)or set(value)!={'warp','result'}:continue
   payload=json.dumps(item,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
   if doc['scope']!=index.scope or hashlib.sha256(payload).hexdigest()!=doc['sha256']:raise RuntimeError('Retained numeric preflight receipt changed')
   try:valid=all(index.session.digest(p)==h for p,h in item['files'].items())
   except OSError:valid=False
   if not valid:skipped+=1;continue
   key=path.stem.removeprefix('result-');index._temporary_write('result',key,item);keys.append(key);count+=1
 required=root/'REQUIRED_PREFLIGHT_RESUME.json'
 if required.exists():
  proof=json.loads(required.read_text('utf8'))
  if proof['owner_pid']==manifest['owner_pid']and not set(proof['retained_audit_keys'])<=set(keys):raise RuntimeError('Required interrupted-source numeric audits were not restored; no repeated preflight allowed')
 report=dict(restored_numeric_warp_audits=count,unavailable_dormant_records=skipped,keys=keys,audio_processed=False,scope=index.scope,source_owner=manifest['owner_pid'])
 p=root/'RESTORED_NUMERIC_PREFLIGHTS.json';t=p.with_suffix('.new');t.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8');t.replace(p)
 return report
