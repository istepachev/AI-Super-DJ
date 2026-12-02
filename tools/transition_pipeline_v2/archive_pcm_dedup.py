"""Keep every original WAV byte; no audio computation or quality decision."""
from pathlib import Path
import hashlib,json,base64,time,os,io
import result_archive as store
import delta_archives as delta
V=Path(__file__).parent
LIMIT_PATCH=1024*1024
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def patches(data,source,limit=LIMIT_PATCH):
 old=hashlib.sha256();out=[];size=0;different=0;too_large=False
 while block:=source.read(65536):
  old.update(block);value=data[size:size+len(block)]
  if len(value)!=len(block):return None
  if value!=block:
   different+=len(value)
   if different>limit:too_large=True
   elif not too_large:out.append(dict(offset=size,data=base64.b64encode(value).decode('ascii')))
  size+=len(block)
 if size!=len(data)or too_large:return None
 return out,old.hexdigest()
def log(event,**fields):
 with(V/'WV_EXACT_DELTA_CONVERSIONS.jsonl').open('a',encoding='utf8')as f:
  f.write(json.dumps(dict(event=event,epoch=time.time(),**fields))+'\n');f.flush();os.fsync(f.fileno())
def compact(media,keep):
 import task_storage
 from wavpack_archives import closed_archive
 state=task_storage.check()
 if state['own_limit_bytes']-state['own_observed_bytes']>=2_000_000_000:return set()
 media.slot.verify();media.slot.dispatch.assert_children_finished()
 usage=V/'NATIVE_LAST_USED.json';restoration=V/'BYTE_RESTORATION.json'
 if not usage.exists()or not restoration.exists():return set()
 metadata=V/'WV_EXACT_DELTA_BASES.json'
 bases=json.loads(metadata.read_text('utf8'))if metadata.exists()else{}
 if not bases:
  restored=json.loads(restoration.read_text('utf8'));assert restored['state']=='completed'
  own=json.loads(usage.read_text('utf8'))['sources'].get('track_27',{})
  for name,digest in own.get('files',{}).items():
   p=Path(name)
   if p.suffix!='.wav'or not p.is_file()or p.stat().st_size>128*1024**2:continue
   roots=[r for r in restored['roots']if p.is_relative_to(Path(r['canonical']))and r.get('retired_temporary_owner')]
   if len(roots)!=1:continue
   root=roots[0];relative=str(p.relative_to(root['canonical']))
   witness=next((f for f in root['files']if f['relative']==relative),None)
   if not witness or witness['sha256']!=digest:continue
   store.safe(p);assert sha(p)==digest and not(Path(root['canonical'])/'.superdj-run.json').exists()
   bases[p.name]=dict(path=str(p),sha256=digest,bytes=p.stat().st_size,ended_root_proof=root['retired_temporary_owner'],byte_restoration_sha256=sha(restoration))
  if bases:
   media.admission('exact_dormant_delta_bases',dict(maximum_new_bytes=65536,peak_ram_bytes=8*1024**2,finishing_bytes=0))
   metadata.write_text(json.dumps(bases,indent=2),'utf8')
 protected={b['path']for b in bases.values()}
 if not bases:return protected
 for b in bases.values():store.safe(b['path']);assert Path(b['path']).is_file()and sha(b['path'])==b['sha256']
 rows=store.rd();groups={}
 for logical,row in rows.items():
  if row.get('codec')!='wavpack_exact_wave_v1':continue
  base=bases.get(Path(logical).name+'@'+str(row['bytes']))or bases.get(Path(logical).name) # size_bound_exact_delta_base
  if not base or row['bytes']!=base['bytes']or logical in keep or logical in protected:continue
  groups.setdefault(row['archive'],[]).append((logical,row,base))
 attempts=0;converted=0;freed=0
 for archive,group in groups.items():
  if attempts>=24:break
  current=store.rd();all_aliases={p for p,r in current.items()if r['archive']==archive}
  if all_aliases!=set(p for p,_,_ in group):continue
  logical,row,base=group[0];q=Path(archive)
  assert q.parent==store.ROOT and q.suffix=='.wv'and row.get('verified_full_original_bytes')is True
  original_stat=closed_archive(q,row['archive_sha256'])
  if original_stat is None:continue
  media.admission('exact_dormant_delta_metadata',dict(maximum_new_bytes=4*1024**2+2*store.MANIFEST.stat().st_size,peak_ram_bytes=512*1024**2,finishing_bytes=0))
  # Original Media.run retains full lease/admission/tool pins/source hashes,
  # OS child registration and normal draining. stdout contains the complete
  # original container, including its WAV header/trailer, never raw PCM only.
  result=media.run('wvunpack',['--no-threads','-q','-l',q,'-'],stage='exact_dormant_delta_full_byte_probe',dependencies=[q,base['path']],estimate=dict(maximum_new_bytes=4*1024**2,peak_ram_bytes=512*1024**2,finishing_bytes=0));attempts+=1
  data=result.stdout
  if len(data)!=row['bytes']or hashlib.sha256(data).hexdigest()!=row['sha256']:
   log('probe_declined_original_layout',archive=str(q),original_archive_preserved=True);continue
  with Path(base['path']).open('rb')as f:patch=patches(data,f)
  del data,result
  if patch is None:
   log('probe_not_a_small_delta',archive=str(q),original_archive_preserved=True);continue
  changed,base_hash=patch;assert base_hash==base['sha256']
  document=dict(schema='entire-wave-delta.v1',sha256=row['sha256'],bytes=row['bytes'],base_logical=base['path'],base_sha256=base_hash,patches=changed)
  delta.reconstruct(document,base['path'])
  blob=store.ROOT/(row['sha256']+'.wave-delta.json')
  if blob.exists():assert json.loads(blob.read_text('utf8'))==document
  else:
   with blob.open('x',encoding='utf8')as f:json.dump(document,f);f.flush();os.fsync(f.fileno())
  replacement=dict(sha256=row['sha256'],bytes=row['bytes'],base_logical=base['path'],base_sha256=base_hash,codec='wave_exact_delta_v1',verified_full_original_bytes=True,archive=str(blob),archive_sha256=sha(blob),archived_epoch=time.time())
  delta.checked(replacement);delta.reconstruct(document,base['path'])
  assert closed_archive(q,row['archive_sha256'])==original_stat
  previous=store.rd();assert all(previous[p]==r for p,r,_ in group)
  updated=dict(previous)
  for p,r,_ in group:updated[p]=dict(replacement)
  backup=V/'epochs'/('wv_to_exact_delta_'+str(time.time_ns())+'.manifest.json');backup.write_bytes(store.MANIFEST.read_bytes())
  log('before_wv_to_exact_delta',logical_paths=sorted(all_aliases),old_archive=str(q),old_archive_sha256=row['archive_sha256'],old_stat=original_stat,replacement=replacement,previous_manifest=str(backup),every_original_wave_byte_verified=True)
  store.save(updated)
  try:
   st=q.stat();assert [st.st_size,st.st_mtime_ns,st.st_dev,st.st_ino]==original_stat;q.unlink()
  except BaseException:store.save(previous);raise
  saved=original_stat[0]-blob.stat().st_size;freed+=saved;converted+=1
  log('wv_replaced_by_exact_delta',old_archive=str(q),delta=str(blob),freed_bytes=saved,musical_attempts_added=0)
  print('Original WAV bytes retained by exact delta:',converted,'reclaimed:',freed,flush=True)
  observed=task_storage.check()
  if observed['own_limit_bytes']-observed['own_observed_bytes']>=2_000_000_000:break
 return protected
