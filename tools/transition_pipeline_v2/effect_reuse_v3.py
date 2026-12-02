"""Exact 3-stream effect receipt matching and persistent no-repair witnesses.

Hash-bound legacy DSP reuse already exists. This adapter avoids repeated
baseline materialization/alignment and complete loop-refusal log scans only
after matching the original receipt and the independently witnessed context.
It never produces/replaces an audio artifact or bypasses original output
restoration, retired-archive guards, admission or final acoustic tests.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from copy import deepcopy
import hashlib
import inspect
import json
import os
from pathlib import Path
import time

try:from .work_reuse import FIELDS,signature,persist_tool
except ImportError:from work_reuse import FIELDS,signature,persist_tool

LOOP_FIELDS=('first_seconds','last_seconds','copies','bars','added_seconds','phase_origin_seconds','join_context_seconds','source_sha256')
VERSION=1


def canonical(v):return json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf8')
def digest(v):return hashlib.sha256(canonical(v)).hexdigest()
def _hex(value):return isinstance(value,str)and len(value)==64 and all(c in '0123456789abcdef'for c in value)


def exact_hashes(hashes):
    if not isinstance(hashes,dict)or set(hashes)!=set(FIELDS)or not all(_hex(v)for v in hashes.values()):raise ValueError('All three exact stream hashes required')
    return {k:hashes[k]for k in FIELDS}


def params_key(kind,params):
    if kind=='pitch':
        if type(params)is not int or params==0:raise ValueError('Explicit absolute pitch semitone integer required')
        return params
    if kind=='loop' and isinstance(params,dict)and set(params)==set(LOOP_FIELDS):return {k:params[k]for k in LOOP_FIELDS}
    raise ValueError('Unknown or incomplete source-effect parameters')


def receipt_metadata(kind,params,inputs,tools,source_id,receipt,expected_signature,*,original_source_sha256=None):
    """Strict metadata match only. An artifact hit additionally needs original
    `ensure` + `sha` for all three outputs. Legacy ID construction preserved.
    """
    try:
        params=params_key(kind,params);inputs=exact_hashes(inputs)
        if expected_signature!=signature(kind,params,inputs,tools):return None
        record,prepared,proof=receipt
        if record.get('id')!=source_id:return None
        if original_source_sha256 is not None and record.get('provenance',{}).get('source_sha256')!=original_source_sha256:return None
        output=exact_hashes(proof['output_sha256']);sub=proof[kind]
        stream_rows=sub['streams']
        if len(stream_rows)!=len(FIELDS)or {v['stream']for v in stream_rows}!=set(FIELDS):return None
        for row in stream_rows:
            key=row['stream']
            if row['input_sha256']!=inputs[key]or row['output_sha256']!=output[key]:return None
        paths={k:prepared[k]for k in FIELDS}
        if any(not isinstance(v,str)or not v for v in paths.values())or len(set(paths.values()))!=3:return None
        provenance=prepared.get('provenance',{})
        if kind=='pitch':
            if sub.get('semitones')!=params or sub.get('scope')!='whole source' or sub.get('explicit_diagnostic_selection')is not True or provenance.get('pitch_adjustment')!=sub:return None
            if record.get('pitch_adjustment')!=sub or prepared.get('diagnostic_edit_sha256')!=output['path']:return None
        else:
            edit=sub['edit'];joins=sub['join_quality']
            if any(edit.get(k)!=params[k]for k in LOOP_FIELDS)or provenance.get('diagnostic_loop')!=sub:return None
            if not all(joins[k]['passed']is True for k in ('path','drum_path'))or not 0<=sub['voice_ratio']<=.02:return None
            if any(not isinstance(r.get('context'),dict)for r in stream_rows):return None
            if any(not _hex(r['context'].get('sha256')) or type(r['context'].get('frames'))is not int or r['context']['frames']<=0 for r in stream_rows):return None
            projected=record.get('projected_loop',{})
            if projected.get('metadata_projection_only')is not False or projected.get('seam_audio_verified')is not True:return None
            # The legacy effect signature binds physical loop coordinates;
            # also bind the complete projected-edit receipt, including its
            # saved prepared-metadata identity and context hash fields.
            if projected.get('edit')!=edit or not prepared.get('diagnostic_edit_sha256')==projected.get('edit_sha256')==digest(edit):return None
        return {'signature':expected_signature,'kind':kind,'parameters':params,'source_id':source_id,'input_sha256':inputs,
            'output_sha256':output,'output_paths':paths,'receipt_sha256':digest(receipt)}
    except (ValueError,TypeError,KeyError,AttributeError):return None


class AlignmentWitnesses:
    """Append-only, exact-bound tiny metadata. No state is inferred from an
    old pitch receipt alone: witness requires executed original no-repair path.
    """
    def __init__(self,path=None):self.path=Path(path)if path is not None else None;self.rows={};self.contexts=set();self.head='0'*64;self.sequence=0;self.offset=0;self._identity=None;self._refresh()
    def _refresh(self):
        if self.path is None or not self.path.exists():
            if self.offset:raise RuntimeError('No-repair witness journal disappeared')
            return
        s=self.path.stat();identity=(s.st_dev,s.st_ino)
        if self._identity is not None and (identity!=self._identity or s.st_size<self.offset):raise RuntimeError('No-repair witness journal externally replaced')
        if s.st_size==self.offset:return
        with self.path.open('rb') as f:
            f.seek(self.offset)
            for line in f:
                if not line.endswith(b'\n'):raise RuntimeError('Partial no-repair witness; reconcile exact owner')
                row=json.loads(line);h=row.pop('sha256')
                if (row['sequence']!=self.sequence+1 or row['previous']!=self.head or digest(row)!=h
                        or row.get('method')!='actual_original_align_no_repair' or row.get('version')!=VERSION):
                    raise RuntimeError('No-repair witness checksum/contract mismatch')
                context=row['context'];inputs=exact_hashes(row['inputs']);self.rows[(context,digest(inputs))]=True;self.contexts.add(context)
                self.sequence=row['sequence'];self.head=h;self.offset+=len(line)
        self._identity=identity
    def has_context(self,context):return context in self.contexts
    def has(self,context,inputs):return (context,digest(exact_hashes(inputs)))in self.rows
    def add_actual(self,context,inputs):
        inputs=exact_hashes(inputs);self._refresh()
        if self.has(context,inputs):return
        row={'version':VERSION,'sequence':self.sequence+1,'previous':self.head,'method':'actual_original_align_no_repair','context':context,'inputs':inputs}
        row['sha256']=digest(row)
        if self.path is not None:
            from superdj.storage_budget import validate_storage_path
            validate_storage_path(self.path);self.path.parent.mkdir(parents=True,exist_ok=True)
            raw=canonical(row)+b'\n'
            with self.path.open('ab') as f:f.write(raw);f.flush();os.fsync(f.fileno())
            self.offset+=len(raw);s=self.path.stat();self._identity=(s.st_dev,s.st_ino)
        self.sequence+=1;self.head=row['sha256'];self.rows[(context,digest(inputs))]=True;self.contexts.add(context)


def alignment_context(prepared,record,identity,tools,align,producer_contract):
    if not _hex(producer_contract):raise ValueError('Exact producer/guard fingerprint required')
    return digest({'version':VERSION,'prepared':prepared,'record':record,'source_id':identity,'tools':tools,
        'align_function_sha256':hashlib.sha256(inspect.getsource(align).encode()).hexdigest(),'producer_contract':producer_contract})


class EffectsV3:
    def __init__(self,witness_path,producer_contract):
        self.witnesses=AlignmentWitnesses(witness_path);self.producer_contract=producer_contract;self.metrics=Counter();self.pending={}

    def _receipt(self,search,sig):
        if sig in search.tool_cache:return search.tool_cache[sig]
        path=search.root/'tool_cache'/('tool-'+sig+'.json')
        if not path.is_file():return None
        return json.loads(path.read_text('utf8'))

    def inputs(self,search,prepared,record,identity,kind,params,align,admission,ensure_baseline,sha,*,before_baseline,before_reuse,loop_refusal_index=None,guard=None):
        started=time.perf_counter();context=alignment_context(prepared,record,identity,search.tools,align,self.producer_contract);session=search.index.session
        self.pending.clear();self.witnesses._refresh()
        # Do not materialize baseline solely to probe a new key. Check only
        # witnessed logical identities via original session digest authority.
        if self.witnesses.has_context(context):
            try:hashes=exact_hashes({k:session.digest(prepared[k])for k in FIELDS})
            except FileNotFoundError:hashes=None
            if hashes and self.witnesses.has(context,hashes):
                if kind=='loop' and loop_refusal_index is not None and loop_refusal_index.find(hashes,params,guard) is not None:
                    # The caller runs the same exact refusal selector below;
                    # no producer or cache restoration is needed for this proof.
                    self.metrics['verified_negative_hits']+=1;self.metrics['baseline_align_calls_avoided']+=1;self.metrics['baseline_ensures_avoided']+=3
                    return deepcopy(prepared),[],hashes
                sig=signature(kind,params_key(kind,params),hashes,search.tools);receipt=self._receipt(search,sig)
                meta=receipt_metadata(kind,params,hashes,search.tools,identity,receipt,sig,
                    original_source_sha256=record.get('provenance',{}).get('source_sha256'))if receipt is not None else None
                if meta is not None:
                    before_reuse();self.pending[sig]=meta;self.metrics['candidate_metadata_hits']+=1
                    self.metrics['candidate_lookup_seconds']+=time.perf_counter()-started
                    # Original code will restore and SHA-check outputs, refuse
                    # retired artifacts and preserve its normal slot policy.
                    return deepcopy(prepared),[],hashes
        self.metrics['miss']+=1
        before_baseline()
        hashes=exact_hashes({k:session.digest(prepared[k])for k in FIELDS})
        for field in FIELDS:ensure_baseline(prepared[field],session)
        aligned,edits=align(prepared,identity,getattr(search,'alignment_root',search.root),admission,search.lease)
        actual=exact_hashes({k:sha(aligned[k])for k in FIELDS})
        if not edits and aligned==prepared and actual==hashes:self.witnesses.add_actual(context,hashes)
        self.metrics['fallback_seconds']+=time.perf_counter()-started
        return aligned,edits,actual

    def confirm(self,sig,record,prepared,proof):
        """Call ONLY after original output restore and all three digest checks."""
        meta=self.pending.pop(sig,None)
        if meta is None:return False
        if {k:prepared[k]for k in FIELDS}!=meta['output_paths']or exact_hashes(proof['output_sha256'])!=meta['output_sha256'] or digest([record,prepared,proof])!=meta['receipt_sha256']:
            raise RuntimeError('Exact effect receipt changed between metadata lookup and original output verification')
        self.metrics['verified_hits']+=1;self.metrics['baseline_align_calls_avoided']+=1;self.metrics['baseline_ensures_avoided']+=3;return True


class LoopRefusalIndex:
    """Guard-specific exact native seam rejection index; append-only refresh.

    The logical selector is identical to the original signature-or-same-
    input/loop-projection guard, requiring the actual witnessed native failure.
    Unknown, partial, unrelated or changed guards never produce a refusal.
    """
    def __init__(self,path,known_reasons):self.path=Path(path);self.known=set(known_reasons);self.offset=0;self._identity=None;self.n=0;self.by_key={};self.metrics=Counter()
    def add(self,row):
        if (row.get('loop_audio_not_produced')is not True or row.get('preparation_charged')is not True or row.get('reason')not in self.known
                or not _hex(row.get('guard_source_sha256'))or not _hex(row.get('signature'))):return
        try:inputs=exact_hashes(row['inputs']);params=params_key('loop',{k:row['view'][k]for k in LOOP_FIELDS})
        except (ValueError,TypeError,KeyError):return
        key=(row['guard_source_sha256'],digest(inputs),digest(params));self.by_key.setdefault(key,deepcopy(row))
    def refresh(self):
        if not self.path.exists():
            if self.offset:raise RuntimeError('Source effect refusal journal disappeared')
            return
        s=self.path.stat();identity=(s.st_dev,s.st_ino)
        if self._identity is not None and (identity!=self._identity or s.st_size<self.offset):raise RuntimeError('Source effect refusal journal externally replaced')
        if s.st_size==self.offset:return
        with self.path.open('rb')as f:
            f.seek(self.offset)
            for line in f:
                if not line.endswith(b'\n'):raise RuntimeError('Partial source effect refusal observation; do not make a new musical refusal')
                row=json.loads(line);self.n+=1;self.offset+=len(line);self.add(row)
                if self.n>4096:raise RuntimeError('Source effect refusal journal exceeds finite bound')
        self._identity=identity;self.metrics['refreshes']+=1
    def find(self,inputs,params,guard):
        self.refresh();self.metrics['lookups']+=1
        try:key=(guard,digest(exact_hashes(inputs)),digest(params_key('loop',params)))
        except (ValueError,TypeError):return None
        found=self.by_key.get(key)
        if found is not None:self.metrics['exact_hits']+=1;return deepcopy(found)
        return None


def transform_source_effects(src):
    """Version-checked pure source transform for the observed real prepare().

    The fresh driver verifies producer pins separately; call only against the
    expected isolated copy. No files written or source DSP imported here.
    """
    def one(a,b):
        nonlocal src
        if src.count(a)!=1:raise ValueError('Source effect contract changed: '+a[:90])
        src=src.replace(a,b)
    one("            __import__('cold_baseline_inputs').before_id(identity,index.session)\n            __import__('live_headroom').before_source_effect(newfiles[identity],search=search,frontier=plan['order'].index(pair[0]))", """            def before_reuse():
                __import__('live_headroom').before_source_effect(newfiles[identity],search=search,frontier=plan['order'].index(pair[0]))
            def before_baseline():
                __import__('cold_baseline_inputs').before_id(identity,index.session)
                before_reuse()""")
    one("            from work_reuse import Effects, persist_tool\n            if not hasattr(search,'indexed_effects'):search.indexed_effects=Effects()", """            from effect_reuse_v3 import EffectsV3,LoopRefusalIndex,persist_tool
            if not hasattr(search,'indexed_effects_v3'):
                producer_contract=hashlib.sha256(Path(__file__).read_bytes()+Path(pitch_source.__code__.co_filename).read_bytes()+Path(loop_source.__code__.co_filename).read_bytes()+Path(align.__code__.co_filename).read_bytes()).hexdigest()
                search.indexed_effects_v3=EffectsV3(search.root/'effect-alignment-v3.jsonl',producer_contract)
                search.loop_refusals_v3=LoopRefusalIndex(search.root/'source_effect_refusals.jsonl',KNOWN_LOOP_REFUSALS)""")
    one("            p,alignment,input_hashes=search.indexed_effects.inputs(search,newfiles[identity],identity,'pitch'if use_pitch else'loop',params,align,admission,ensure_exact_baseline,sha)", "            p,alignment,input_hashes=search.indexed_effects_v3.inputs(search,newfiles[identity],lookup[identity],identity,'pitch'if use_pitch else'loop',params,align,admission,ensure_exact_baseline,sha,before_baseline=before_baseline,before_reuse=before_reuse,loop_refusal_index=search.loop_refusals_v3,guard=guard_id)")
    one("""            if refusal_log.exists():
                history=[json.loads(line)for line in refusal_log.read_text('utf-8').splitlines()]
                if len(history)>4096:raise RuntimeError('Source effect refusal journal exceeds finite bound')
                if any(item['guard_source_sha256']==guard_id and(item['signature']==signature or(not use_pitch and item.get('inputs')==input_hashes and {k:item['view'].get(k)for k in loop_fields}==params))for item in history):raise ValueError('Prior exact input/loop guard refusal; no repeated preparation')""", """            if not use_pitch and search.loop_refusals_v3.find(input_hashes,params,guard_id) is not None:
                raise ValueError('Prior exact input/loop guard refusal; no repeated preparation')""")
    one("                    if sha(p[k])!=proof['output_sha256'][k]:raise RuntimeError('Retained source-effect artifact changed')\n            elif use_pitch:", "                    if sha(p[k])!=proof['output_sha256'][k]:raise RuntimeError('Retained source-effect artifact changed')\n                search.indexed_effects_v3.confirm(signature,r,p,proof) # old actual-byte guards executed\n            elif use_pitch:")
    compile(src,'fresh-effect-v3','exec');return src


def _reviewed_prior_revision(src):
    """Validated intervening changes from the pinned 26 Nov source effect."""
    replacements=(
        ("    for edge in proposal['edges']:\n        if edge.get('finite_placeholder'):edge['native_switch_authority_sha256']=renderer_factory.cut_authority(edge['from'],edge['to'],edge)",
         "    # Verify original authority and rebind only prospective metadata.\n    from projected_switch_integrity import rebind_projection\n    rebind_projection(search,plan,proposal,renderer_factory.cut_authority)"),
        ("            __import__('live_headroom').before_source_effect(newfiles[identity])",
         "            __import__('live_headroom').before_source_effect(newfiles[identity],search=search,frontier=plan['order'].index(pair[0]))"),
        ("                from superdj_rebuild.errors import ServiceBlocked\n                raise ServiceBlocked('Interrupted tool must restore the exact completed artifact; never rerun streams',producer_started=False)",
         "                raise ServiceBlocked('Interrupted tool must restore the exact completed artifact; never rerun streams',producer_started=False)"),
        ("                from result_archive import ensure\n                for k in('path','vocal_path','drum_path'):\n                    ensure(p[k],search.index.session)",
         "                from result_archive import ensure\n                retired=__import__('sealed_draft_index').files(search.root)\n                for k in('path','vocal_path','drum_path'):\n                    if retired.get(p[k])==proof['output_sha256'][k]:raise __import__('superdj_rebuild.errors',fromlist=['ServiceBlocked']).ServiceBlocked('An obsolete sealed source-effect archive was unexpectedly requested; never rerender a consumed effect',producer_started=False)\n                    ensure(p[k],search.index.session)"))
    for old,new in replacements:
        if src.count(old)!=1:raise ValueError('Historical reviewed source effect revision mismatch')
        src=src.replace(old,new)
    return src


def bind_invariant_revision(invariant_source,original_effect_bytes,transformed_effect_bytes,installed_effect_path,
                            *,pinned_effect_bytes=None,projection_baseline_bytes=None,installed_projection_bytes=None,installed_projection_path=None):
    """Rebind only the reviewed pitch-projection source-effect pin.

    Original geometry analysis precedes the final `for identity,... in
    selected` physical effect stage. Prove exact AST identity of that prefix
    and all other top-level functions, and exact output of the reviewed reuse
    transform. Other invariant and producer pins stay unchanged. Call AFTER
    exact final install bytes are chosen, before importing the fresh invariant.
    """
    import ast
    old_raw=bytes(original_effect_bytes);new_raw=bytes(transformed_effect_bytes)
    normal=lambda b:b.decode('utf-8').replace('\r\n','\n')
    old,new=normal(old_raw),normal(new_raw)
    if transform_source_effects(old)!=new:raise ValueError('Source effect bytes are not exact reviewed reuse transform')
    old_ast=ast.parse(old);new_ast=ast.parse(new)
    def partition(tree):
        others=[];prefix=None
        for node in tree.body:
            if isinstance(node,ast.FunctionDef)and node.name=='prepare':
                boundary=[i for i,n in enumerate(node.body)if isinstance(n,ast.For)and isinstance(n.iter,ast.Name)and n.iter.id=='selected']
                if len(boundary)!=1:raise ValueError('Projected geometry / physical effect boundary changed')
                prefix=ast.dump(ast.Module(body=node.body[:boundary[0]],type_ignores=[]),include_attributes=False)
            else:others.append(ast.dump(node,include_attributes=False))
        if prefix is None:raise ValueError('Missing source projection function')
        return others,prefix
    if partition(old_ast)!=partition(new_ast):raise ValueError('Non-physical source logic changed; no invariant pin extension')
    tree=ast.parse(invariant_source);assignment=[n for n in tree.body if isinstance(n,ast.Assign)and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)and n.targets[0].id=='PITCH_PROJECTION_PINS']
    if len(assignment)!=1:raise ValueError('Missing original pitch projection pins')
    node=assignment[0];pins=ast.literal_eval(node.value);source_keys=[k for k in pins if k.replace('\\','/').endswith('/source_effects.py')]
    if len(source_keys)!=1:raise ValueError('Ambiguous original source effect pin')
    key=source_keys[0]
    resolved_stale=False;projection_pin=None
    if pins[key]!=hashlib.sha256(old_raw).hexdigest():
        # A known prior source-effect revision made the historical path pin
        # stale. Restore the exact proved chain instead of ignoring mismatch.
        if pinned_effect_bytes is None or hashlib.sha256(pinned_effect_bytes).hexdigest()!=pins[key]:
            raise ValueError('Original source effect pin mismatch; need exact historical pinned source')
        if _reviewed_prior_revision(normal(pinned_effect_bytes))!=old:
            raise ValueError('Historical pinned source does not yield current reviewed revision')
        if projection_baseline_bytes is None or hashlib.sha256(projection_baseline_bytes).hexdigest()!='a20c42a974f7adf34d1984158c8118480ccec56af4c4456ecd6f5484bbd47ffe':
            raise ValueError('Reviewed native switch projection module missing or modified')
        if installed_projection_bytes is None or installed_projection_path is None:
            raise ValueError('Exact installed switch projection dependency required')
        projection=normal(projection_baseline_bytes);actual_projection=normal(installed_projection_bytes)
        marker="    if not old:return []\n    for key in old:del book.state['steps'][key]"
        allowed=projection.replace(marker,"    if not old:return []\n    book.flush_prechecks()\n    for key in old:del book.state['steps'][key]")
        if actual_projection not in (projection,allowed):raise ValueError('Installed switch projection differs from original / journal-only flush revision')
        projection_pin=(str(Path(installed_projection_path).resolve()),hashlib.sha256(installed_projection_bytes).hexdigest());resolved_stale=True
    # Keep every other pin, including retarget_pitch_record and pitch_source.
    target=str(Path(installed_effect_path).resolve());replacement={target if k==key else k:hashlib.sha256(new_raw).hexdigest()if k==key else v for k,v in pins.items()}
    if projection_pin:replacement[projection_pin[0]]=projection_pin[1]
    lines=invariant_source.splitlines(keepends=True)
    if node.lineno!=node.end_lineno:raise ValueError('Original pin declaration shape changed')
    old_line=lines[node.lineno-1];ending='\r\n'if old_line.endswith('\r\n')else '\n'if old_line.endswith('\n')else ''
    lines[node.lineno-1]='PITCH_PROJECTION_PINS='+repr(replacement)+ending
    output=''.join(lines);compile(output,'fresh-source-invariant-v3','exec')
    return output,{'original_effect_sha256':pins[key],'new_effect_sha256':replacement[target],
        'installed_effect_path':target,'other_pins_unchanged':True,'pre_physical_projection_ast_unchanged':True,
        'prior_pin_chain_reconciled':resolved_stale,'new_projection_dependency':projection_pin}
