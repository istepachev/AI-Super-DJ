"""Inventory only byte-witnessed, closed intermediate WAVs from ended owned runs."""
from pathlib import Path
import json,hashlib
V=Path(__file__).parent

def candidates(media,keep):
 import result_archive as archive
 from postpremix_release import witness
 media.slot.verify();media.slot.dispatch.assert_children_finished()
 rd=lambda p:json.loads(p.read_text('utf8'))
 if not(V/'selected_plan.json').exists():
  if any(any((V/folder).glob('*.json')) for folder in ('ladders','native_deck_receipts','passed_local_receipts','passed_echo_receipts')):raise RuntimeError('Restored native intermediates require their exact selected plan')
  return{} # genuinely fresh programme: no closed restored intermediate exists
 protected=set(keep);current=rd(V/'selected_plan.json')
 protected.update(__import__('live_audio_inputs').paths(current['records'],current['prepared']))
 # Keep every passed mixed piece directly usable. Archive only its unused inputs.
 for folder in('passed_local_receipts','passed_echo_receipts'):
  for p in(V/folder).rglob('*.json'):
   value=rd(p).get('value',{})
   if value.get('path'):protected.add(str(Path(value['path']).resolve()))
 # A saved pre-backend continuation needs its exact raw unit input on entry.
 for proof_path in rd(V/'REBUILD_PACKET.json').get('native_service_continuations',{}).values():
  proof=rd(Path(proof_path));proof_hash=__import__('hashlib').sha256(Path(proof_path).read_bytes()).hexdigest()
  marker=V/'native_service_continuations'/('used-'+proof['attempt_id'][:16]+'-'+proof_hash[:16]+'.json')
  if marker.is_file():continue
  slot=str(proof['native_position']).zfill(2)
  for p in(V/'working').glob('run-*/programme/render/actual_*/track-'+slot+'-input.wav'):
   if str(p.parent.relative_to(p.parents[3]))==proof['retained_unit_directory']:protected.add(str(p))
 archived=archive.rd();found={};sources={}
 manifests=[V/'BYTE_RESTORATION.json',*sorted((V/'epochs').glob('byte_restoration_before_*.json'),reverse=True)]
 for manifest in manifests:
  if not manifest.is_file():continue
  document=rd(manifest)
  if document.get('state')!='completed':continue
  for root in document.get('roots',[]):
   if not root.get('retired_temporary_owner'):continue
   base=Path(root['canonical']);assert base.resolve()==base and base.is_relative_to(V/'working')
   for item in root['files']:
    p=base/item['relative'];logical=str(p)
    if logical in protected or logical in archived or logical in found or p.suffix!='.wav'or not p.is_file():continue
    assert p.resolve()==p and p.is_relative_to(base)
    proof=witness(p)
    if proof['stat'][0]!=item['bytes']or proof['sha256']!=item['sha256']:raise RuntimeError('Closed intermediate changed after original restoration witness')
    found[logical]=proof['sha256'];sources[logical]=dict(restoration_manifest=str(manifest),original_byte_witness=item,closed_witness=proof)
 if sources:
  target=V/'CLOSED_INTERMEDIATE_ARCHIVE_SELECTION.json'
  target.write_text(json.dumps(dict(files=sources,original_bytes_preserved=True,physical_DSP_attempts_added=0),indent=2),'utf8')
 return found
