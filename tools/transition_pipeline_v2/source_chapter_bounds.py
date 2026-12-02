"""Generalized exact nominal source chapter capacity; no hard-coded source pair."""
from pathlib import Path
import json
from strict_ladder import digest
from generalized_chapter_sweep import run,hints,sha
EXPECTED_BASE='f7ba250c5c90a9341198e1b13f3ae608cd67ff1d2c1c5c6ae83ed10ec075d32a'
def preserved(pair):
 p=Path(__file__).with_name('UNIVERSAL_CHAPTER_SCOPE.json')
 if not p.is_file():return None
 return json.loads(p.read_text('utf8'))['previous_selector_bindings'].get('|'.join(pair))
def selector_binding(pair):
 old=preserved(pair)
 if old is not None:return old # exactly preserve the already closed prefix
 return dict(metadata_selector_sha256=sha(Path(__file__)),universal_source_sweep_sha256=sha(Path(__file__).with_name('generalized_chapter_sweep.py')))
def survey(plan,rows,pair,node,controls,*,minimum_chapter=179.95):
 if preserved(pair)is not None:return None # original new-source selector did not run here
 return run(plan,rows,pair,node,controls,minimum_chapter=minimum_chapter,base_sha256=EXPECTED_BASE,engine=Path(__file__).parent)
def refusal(plan,rows,pair,node,controls,*,minimum_chapter=179.95):
 result=survey(plan,rows,pair,node,controls,minimum_chapter=minimum_chapter)
 if not result or not result['impossible']:return None
 return dict(kind='explicit_source_contract',proof_sha256=digest(result['context']),context=result['context'],variant_id=node['variant_id'],reason='Complete source beat-CUE sweep cannot satisfy the unchanged nominal chapter constraint; frequency curves cannot change the available source clock')
