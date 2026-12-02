"""Byte-exact block sharing for dormant WAV containers; never processes samples."""
from pathlib import Path
import hashlib,json,io,os,time,zipfile
V=Path(__file__).parent
CODEC='exact_block_copy_v1'
CHUNK=65536
MAX_BYTES=512*1024**2

def sha(path):
 with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()

def index_blocks(source):
 source.seek(0);h=hashlib.sha256();offset=0;blocks={}
 while block:=source.read(CHUNK):
  h.update(block);blocks.setdefault((len(block),hashlib.sha256(block).digest()),offset);offset+=len(block)
 return dict(blocks=blocks,sha256=h.hexdigest(),bytes=offset)

def build(data,index,base,source=None):
 assert 0<len(data)<=MAX_BYTES and index['sha256']==base['sha256']and index['bytes']==base['bytes']
 segments=[];literal=bytearray();copied=0;shift=0
 for at in range(0,len(data),CHUNK):
  block=data[at:at+CHUNK];offset=index['blocks'].get((len(block),hashlib.sha256(block).digest()))
  if offset is None and source is not None:
   radii=(4096,1048576)if at//CHUNK%32==1 else(4096,)
   for radius in radii:
    start=max(0,at+shift-radius);source.seek(start);region=source.read(len(block)+2*radius);where=region.find(block)
    if where>=0:offset=start+where;shift=offset-at;break
  kind='base'if offset is not None else'literal'
  if kind=='literal':offset=len(literal);literal.extend(block)
  else:copied+=len(block)
  if segments and segments[-1]['kind']==kind and segments[-1]['offset']+segments[-1]['bytes']==offset:segments[-1]['bytes']+=len(block)
  else:segments.append(dict(kind=kind,offset=offset,bytes=len(block)))
 literal=bytes(literal)
 doc=dict(schema=CODEC,sha256=hashlib.sha256(data).hexdigest(),bytes=len(data),base_logical=base['path'],base_sha256=base['sha256'],base_bytes=base['bytes'],literal_bytes=len(literal),literal_sha256=hashlib.sha256(literal).hexdigest(),segments=segments)
 validate(doc);return doc,literal,copied

def validate(d):
 assert d['schema']==CODEC and type(d['bytes'])is int and 0<d['bytes']<=MAX_BYTES
 assert type(d['base_bytes'])is int and 0<d['base_bytes']<=MAX_BYTES
 assert type(d['literal_bytes'])is int and 0<=d['literal_bytes']<=d['bytes']
 for k in('sha256','base_sha256','literal_sha256'):assert len(d[k])==64 and all(c in'0123456789abcdef'for c in d[k])
 assert 0<len(d['segments'])<=20000
 total=literal=0
 for s in d['segments']:
  assert set(s)=={'kind','offset','bytes'}and s['kind']in('base','literal')
  assert type(s['offset'])is int and s['offset']>=0 and type(s['bytes'])is int and s['bytes']>0
  if s['kind']=='base':assert s['offset']+s['bytes']<=d['base_bytes']
  else:assert s['offset']==literal;literal+=s['bytes']
  total+=s['bytes']
 assert total==d['bytes']and literal==d['literal_bytes']

def reconstruct(d,base,literal,output=None):
 validate(d)
 for stream,key,size_key in((base,'base_sha256','base_bytes'),(literal,'literal_sha256','literal_bytes')):
  stream.seek(0);original=hashlib.sha256();size=0
  while block:=stream.read(CHUNK):original.update(block);size+=len(block)
  assert original.hexdigest()==d[key]and size==d[size_key]
 h=hashlib.sha256();total=0
 for s in d['segments']:
  source=base if s['kind']=='base'else literal;source.seek(s['offset']);remaining=s['bytes']
  while remaining:
   block=source.read(min(CHUNK,remaining));assert block and len(block)<=remaining
   if output is not None:output.write(block)
   h.update(block);remaining-=len(block);total+=len(block)
 assert total==d['bytes']and h.hexdigest()==d['sha256'];return h.hexdigest()

def checked(row,session=None):
 import result_archive as store
 archive=store.safe(row['archive']);assert row['codec']==CODEC and row['verified_full_original_bytes']is True
 digest=session.digest if session is not None else sha
 assert digest(archive)==row['archive_sha256']
 with zipfile.ZipFile(archive)as z:
  assert set(z.namelist())=={'document.json','literal.bin'}and z.getinfo('document.json').file_size<=4*1024**2
  d=json.loads(z.read('document.json'));validate(d)
  for k in('sha256','bytes','base_logical','base_sha256'):assert d[k]==row[k]
  assert z.getinfo('literal.bin').file_size==d['literal_bytes']
 base=store.safe(d['base_logical'])
 if base.is_file():assert digest(base)==d['base_sha256']and base.stat().st_size==d['base_bytes']
 else:__import__('archive_to_archive_blocks').checked_base(d)
 return d

def install(media):
 import result_archive as store
 normal=store.ensure;normal_digest=getattr(store,'archived_digest',None)
 def ensure(path,session):
  p=Path(path)
  if p.is_file():return p
  row=store.rd().get(str(p))
  if not row or row.get('codec')!=CODEC:return normal(path,session)
  media.slot.verify();d=checked(row,session);store.safe(p)
  __import__('task_storage').check(d['bytes']+65536);session.work_budget.check(additional=d['bytes']+65536)
  media.admission('restore_exact_container_blocks',dict(maximum_new_bytes=d['bytes']+65536,peak_ram_bytes=16*1024**2,finishing_bytes=0))
  target=p.with_suffix('.block-restore-incomplete.wav');assert not target.exists();p.parent.mkdir(parents=True,exist_ok=True)
  with zipfile.ZipFile(row['archive'])as z,z.open('literal.bin')as literal,__import__('archive_to_archive_blocks').open_base(d,media)as base,target.open('xb')as out:
   reconstruct(d,base,literal,out);out.flush();os.fsync(out.fileno())
  assert target.stat().st_size==d['bytes']and sha(target)==d['sha256'];target.replace(p);return p
 def archived_digest(path):
  row=store.rd().get(str(Path(path)))
  if not row or row.get('codec')!=CODEC:return normal_digest(path)if normal_digest else None
  media.slot.verify();media.admission('verify_exact_container_block_archive',dict(maximum_new_bytes=0,peak_ram_bytes=16*1024**2,finishing_bytes=0))
  from superdj.execution import current
  checked(row,current());return row['sha256']
 store.ensure=ensure;store.archived_digest=archived_digest

def verify(row,media):
 from superdj.execution import current
 media.slot.verify();return checked(row,current())

def compact(media,keep):
 import task_storage,result_archive as store
 from postpremix_release import witness
 from wavpack_archives import closed_archive
 state=task_storage.check()
 if state['own_limit_bytes']-state['own_observed_bytes']>=2_000_000_000:return set()
 media.slot.verify();media.slot.dispatch.assert_children_finished()
 rows=store.rd();bases={}
 metadata=V/'WV_EXACT_DELTA_BASES.json'
 for b in json.loads(metadata.read_text('utf8')).values()if metadata.exists()else[]:
  p=Path(b['path'])
  if p.is_file()and p.stat().st_size<=MAX_BYTES:bases[str(p)]=dict(path=str(p),sha256=b['sha256'],bytes=b['bytes'])
 if not(V/'NATIVE_LAST_USED.json').exists():
  if any((V/'native_deck_receipts').glob('*.json')):raise RuntimeError('Native use inventory missing')
  return set()
 usage=json.loads((V/'NATIVE_LAST_USED.json').read_text('utf8'))['sources']
 order=json.loads((V/'BUILD_REQUEST.json').read_text('utf8'))['source_order'];positions={identity:i+1 for i,identity in enumerate(order)}
 frontier=sorted((identity for identity in usage if identity in positions),key=positions.get,reverse=True)[:3]
 for identity in frontier:
  slot=str(positions[identity]).zfill(2)
  for p,h in usage[identity].get('files',{}).items():
   q=Path(p)
   if q.name not in('track-'+slot+'-warped.wav','voice-'+slot+'.wav')or not q.is_file():continue
   proof=witness(q);assert proof['sha256']==h
   bases[p]=dict(path=p,sha256=h,bytes=proof['stat'][0])
 protected=set(bases)
 for row in rows.values():
  if row.get('codec')==CODEC:protected.add(row['base_logical'])
 if not bases:return protected
 assert len(bases)<=10
 indexes={};by_name={}
 for b in bases.values():
  store.safe(b['path']);assert sha(b['path'])==b['sha256']
  with Path(b['path']).open('rb')as source:index=index_blocks(source)
  assert index['bytes']==b['bytes']and index['sha256']==b['sha256'];indexes[b['path']]=index
  by_name.setdefault(Path(b['path']).name,[]).append(b)
 groups={}
 for logical,row in rows.items():
  if row.get('codec')!='wavpack_exact_wave_v1'or logical in keep or logical in protected or Path(logical).is_file():continue
  if Path(logical).name not in by_name or row['bytes']>MAX_BYTES:continue
  groups.setdefault(row['archive'],[]).append((logical,row))
 journal=V/'EXACT_BLOCK_BYTE_ARCHIVAL.jsonl';probes={}
 if journal.exists():
  lines=journal.read_text('utf8').splitlines();assert len(lines)<=4000
  for line in lines:
   event=json.loads(line)
   if event['event']=='no_benefit':probes[event['probe']]=True
 def log(event,**fields):
  with journal.open('a',encoding='utf8')as f:f.write(json.dumps(dict(event=event,epoch=time.time(),**fields))+'\n');f.flush();os.fsync(f.fileno())
 attempted=converted=freed=0;declines={}
 for archive,group in sorted(groups.items(),key=lambda x:Path(x[0]).stat().st_size,reverse=True):
  if attempted>=24:break
  logical,row=group[0];name=Path(logical).name
  if declines.get(name,0)>=4:continue
  current=store.rd();aliases={p for p,r in current.items()if r['archive']==archive}
  if aliases!=set(p for p,_ in group):continue
  candidates=by_name[name];probe=hashlib.sha256(json.dumps([row['archive_sha256'],sorted(b['sha256']for b in candidates),CODEC,CHUNK]).encode()).hexdigest()
  if probe in probes:continue
  q=Path(archive);stat=closed_archive(q,row['archive_sha256'])
  if stat is None:continue
  media.admission('exact_container_block_comparison',dict(maximum_new_bytes=row['bytes']+4*1024**2,peak_ram_bytes=512*1024**2,finishing_bytes=0))
  result=media.run('wvunpack',['--no-threads','-q','-l',q,'-'],stage='exact_container_block_probe',dependencies=[q,*[b['path']for b in candidates]],estimate=dict(maximum_new_bytes=4*1024**2,peak_ram_bytes=512*1024**2,finishing_bytes=0));attempted+=1
  data=result.stdout;assert len(data)==row['bytes']and hashlib.sha256(data).hexdigest()==row['sha256']
  best=None
  for base in candidates:
   with Path(base['path']).open('rb')as source:document,literal,copied=build(data,indexes[base['path']],base,source)
   if best is None or len(literal)<len(best[1]):best=document,literal,copied
  document,literal,copied=best;del data,result,best
  if copied<row['bytes']*.4 or len(literal)>=stat[0]-1048576:
   log('no_benefit',probe=probe,archive=archive,all_original_bytes_preserved=True);declines[name]=declines.get(name,0)+1;del literal;continue
  blob=store.ROOT/(row['sha256']+'.block-copy.zip');assert not blob.exists()
  with zipfile.ZipFile(blob,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=3)as z:
   z.writestr('document.json',json.dumps(document,separators=(',',':')));z.writestr('literal.bin',literal)
  del literal
  if blob.stat().st_size>=stat[0]-1048576:
   blob.unlink();log('no_benefit',probe=probe,archive=archive,all_original_bytes_preserved=True);declines[name]=declines.get(name,0)+1;continue
  replacement=dict(codec=CODEC,archive=str(blob),archive_sha256=sha(blob),sha256=row['sha256'],bytes=row['bytes'],base_logical=document['base_logical'],base_sha256=document['base_sha256'],verified_full_original_bytes=True)
  checked(replacement)
  for _ in range(2):
   with zipfile.ZipFile(blob)as z,z.open('literal.bin')as l,Path(document['base_logical']).open('rb')as b:reconstruct(document,b,l)
  assert closed_archive(q,row['archive_sha256'])==stat
  previous=store.rd();assert all(previous[p]==old for p,old in group)
  backup=V/'epochs'/('exact_block_bytes_'+str(time.time_ns())+'.manifest.json');backup.write_bytes(store.MANIFEST.read_bytes())
  updated=dict(previous)
  for p,old in group:updated[p]=dict(replacement)
  log('before_replacement',old_archive=archive,old_archive_sha256=row['archive_sha256'],old_stat=stat,logical_paths=sorted(aliases),replacement=replacement,previous_manifest=str(backup),every_original_byte_verified_twice=True)
  store.save(updated)
  try:
   st=q.stat();assert[st.st_size,st.st_mtime_ns,st.st_dev,st.st_ino]==stat;q.unlink()
  except BaseException:store.save(previous);raise
  saved=stat[0]-blob.stat().st_size;converted+=1;freed+=saved
  log('replaced',archive=archive,exact_archive=str(blob),reclaimed_bytes=saved,musical_attempts_added=0)
  print('Dormant container bytes shared exactly:',converted,'reclaimed:',freed,flush=True)
  state=task_storage.check()
  if state['own_limit_bytes']-state['own_observed_bytes']>=2_000_000_000:break
 return protected
