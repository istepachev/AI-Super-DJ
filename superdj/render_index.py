"""Small content-addressed render decisions; never substitute metadata for PCM QA."""
from copy import deepcopy
from pathlib import Path
import hashlib,json,os,threading,time
from contextlib import contextmanager
from collections import OrderedDict
from contextvars import ContextVar

_correction_budget=ContextVar('superdj_indexed_backend_corrections',default=None)


def indexed_compensate(function,*args,**options):
    budget=_correction_budget.get()
    if budget is not None and budget['used']>=budget['maximum']:
        raise ValueError('Candidate backend-correction budget exhausted; retain the best audited result or choose another window')
    value=function(*args,**options)
    if budget is not None:budget['used']+=1
    return value


class RenderSearchBudgetExceeded(RuntimeError):
    def __init__(self,info):
        self.info=info
        super().__init__('Render search budget exhausted for '+', '.join(info['source_ids'])+
                         '; choose another compatible window/neighbour or optional source; audio checks remain required')


class RenderIndexServiceError(RuntimeError):
    """An accepted or indexed result is unavailable, not a musical refusal."""
    def __init__(self,info):
        self.info={'kind':'accepted_result_service',**info}
        super().__init__('Render index service error: '+str(info.get('reason','required result unavailable'))+
                         '; restore exact artifacts or repeat their complete native QA, never reject a source on this evidence')


def clip_dependencies(value):
    """The rebasing tag is bookkeeping; all actual edited features stay keyed.

    Keep the tag in the renderer record so old saved voice timelines remain
    idempotent. Its hash contains temporary paths, unlike content-checked file
    references and the actual rebased profile that still participate below.
    """
    row=value.get('record',{})
    if 'render_evidence_timeline_signature'not in row:return value
    result=dict(value);result['record']=dict(row)
    result['record'].pop('render_evidence_timeline_signature')
    return result


def _packed(value):
    return json.dumps(value,sort_keys=True,allow_nan=False,separators=(',',':'))


class RenderIndex:
    def __init__(self,session,scope,*,track_count=1,max_group_candidates=6,
                 recovery_seconds=180.,max_extra_candidates=None,max_backend_corrections=3,source_identities=None,
                 programme_limit_enabled=True):
        if not isinstance(scope,str)or not scope:raise ValueError('Render index needs an explicit programme scope')
        if isinstance(max_group_candidates,bool)or not isinstance(max_group_candidates,int)or not 1<=max_group_candidates<=16:
            raise ValueError('Render candidate limit must be 1–16')
        if not 1<=recovery_seconds<=3600:raise ValueError('Invalid recovery time budget')
        self.session=session;self.scope=hashlib.sha256(scope.encode()).hexdigest()
        self.limit=max_group_candidates;self.seconds=float(recovery_seconds)
        self.source_identities=dict(source_identities or {});self.baselines={}
        if isinstance(max_backend_corrections,bool)or not isinstance(max_backend_corrections,int)or not 0<=max_backend_corrections<=9:
            raise ValueError('Backend correction budget must be 0–9')
        self.backend_limit=max_backend_corrections
        self.extra_limit=max(16,2*track_count)if max_extra_candidates is None else max_extra_candidates
        if isinstance(self.extra_limit,bool)or not isinstance(self.extra_limit,int)or self.extra_limit<0:raise ValueError('Invalid programme retry budget')
        if type(programme_limit_enabled)is not bool:raise ValueError('Programme limit mode must be explicit')
        if not programme_limit_enabled and max_extra_candidates is not None:
            raise ValueError('A diagnostic-only programme counter must not also specify a shared candidate cap')
        self.programme_limit_enabled=programme_limit_enabled
        self.memory=OrderedDict();self.memory_sizes={};self.memory_bytes=0;self.memory_limit=16*1024**2
        self.lock=threading.RLock();self.key_locks={}
        self.token=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:20]
        policy=_packed({'candidates':self.limit,'seconds':self.seconds,'extra':self.extra_limit,
                        'backend':self.backend_limit,'programme_limit_enabled':self.programme_limit_enabled})
        namespace=hashlib.sha256((self.token+self.scope+policy).encode()).hexdigest()[:20]
        self.root=session.root/'ri1'/namespace if session.persistent else None
        self.temporary_root=session.work/'render-index-metadata'/namespace if not session.persistent else None
        # Audio remains in its run-owned location. The complete accepted clip /
        # overlap descriptors and refused contexts have a bounded, non-evicting
        # tier; speculative source measurements may use only the residual space.
        self.metadata_disk_limit=512*1024**2
        self.measurement_disk_limit=64*1024**2
        self.metadata_files=OrderedDict();self.metadata_bytes=0;self.measurement_disk_bytes=0
        self.invalid_results={}
        self.compatible_stage_engines={};self.retained_artifact_roots=()
        if self.temporary_root is not None:
            from .storage_budget import validate_storage_path
            validate_storage_path(self.temporary_root);session.check_storage();self.temporary_root.mkdir(parents=True,exist_ok=True)
        self.results=OrderedDict();self.result_bytes=0;self.result_limit=32*1024**2
        self.memory_only_results=set();self.memory_only_decisions=set()
        self.semantic_clip_keys=OrderedDict();self.semantic_clip_limit=2048
        self.signal_identities=OrderedDict()
        self.signal_lock=threading.RLock()
        self.metrics=session.metrics.setdefault('render_index',{'fresh_candidates':0,'replayed_rejections':0,'accepted_lookups':0,'producer_seconds':0.,'budget_refusals':0})
        self.metrics['programme_limit_enabled']=self.programme_limit_enabled

    def _stage_engine(self,stage):
        return self.compatible_stage_engines.get(stage) or self.session.objects.engine_for(stage)

    def _temporary_path(self,kind,key):
        import re
        if kind not in ('accepted','result','invalid'):raise ValueError('Invalid temporary metadata kind')
        if not re.fullmatch('[0-9a-f]{64}',key):key=hashlib.sha256(key.encode()).hexdigest()
        return self.temporary_root/(kind+'-'+key+'.json')

    def _temporary_read(self,kind,key):
        if self.temporary_root is None:return None
        path=self._temporary_path(kind,key)
        try:
            document=json.loads(path.read_text(encoding='utf-8'))
            value=document['value']
            actual=hashlib.sha256(_packed(value).encode()).hexdigest()
            if document['scope']!=self.scope or actual!=document['sha256']:
                if kind=='result':
                    with self.lock:
                        self.invalid_results[key]={'kind':'metadata_corrupt','key':key,'path':str(path),
                            'expected_sha256':document['sha256'],'actual_sha256':actual,
                            'scope_matches':document['scope']==self.scope}
                return None
            with self.lock:
                # Legacy result files with no retention tag are conservatively
                # classified as required until their complete decision is known.
                self._register_metadata(path,kind!='result' or value.get('retention')!='measurement',path.stat().st_size)
                self._touch_metadata(path)
            return value
        except(OSError,ValueError,KeyError,TypeError)as exc:
            with self.lock:
                if not path.exists():self._forget_metadata(path)
                elif kind=='result':
                    self.invalid_results.setdefault(key,{'kind':'metadata_unreadable','key':key,
                        'path':str(path),'reason':type(exc).__name__})
            return None

    def _forget_metadata(self,path):
        old=self.metadata_files.pop(path,None)
        if old is not None:
            size,required=old;self.metadata_bytes-=size
            if not required:self.measurement_disk_bytes-=size

    def _register_metadata(self,path,required,size):
        self._forget_metadata(path);self.metadata_files[path]=(size,required);self.metadata_bytes+=size
        if not required:self.measurement_disk_bytes+=size

    def _touch_metadata(self,path):
        if path in self.metadata_files:
            self.metadata_files.move_to_end(path)
            # Disk hits and RAM hits refresh the same expendable tier, rather
            # than evicting popular measurements by their original write time.
            if not self.metadata_files[path][1]:
                try:os.utime(path,None)
                except OSError:pass # An access timestamp is not an integrity witness.

    def _temporary_write(self,kind,key,value,*,required=True):
        with self.lock:return self._temporary_write_locked(kind,key,value,required=required)

    def _temporary_write_locked(self,kind,key,value,*,required=True):
        if self.temporary_root is None:return False
        return bool(self._temporary_batch_write([(kind,key,value,required)]))

    def _temporary_batch_write(self,items):
        """One bounded metadata admission, with no directory scan per item."""
        if self.temporary_root is None:return set()
        from .storage_budget import StorageLimitError
        items=sorted(items,key=lambda row:not row[3])
        selected={};reserved=0;reserved_measurements=0
        for kind,key,value,required in items:
            path=self._temporary_path(kind,key)
            if path in selected:raise ValueError('Duplicate metadata admission')
            packed=_packed(value).encode()
            document={'scope':self.scope,'sha256':hashlib.sha256(packed).hexdigest(),'value':value}
            # Compact JSON envelope size; allow whitespace/encoding overhead
            # conservatively when the shared writer uses human-readable JSON.
            size=len(packed)+512
            old_size,old_required=self.metadata_files.get(path,(0,required))
            required=required or old_required
            def fits():
                return (self.metadata_bytes+reserved+size-old_size<=self.metadata_disk_limit
                        and (required or self.measurement_disk_bytes+reserved_measurements+size-
                             (old_size if not old_required else 0)<=self.measurement_disk_limit))
            while not fits():
                victim=next((p for p,(_,pin) in self.metadata_files.items()
                             if not pin and p!=path and p not in selected),None)
                if victim is None:break
                victim.unlink(missing_ok=True);self._forget_metadata(victim)
                self.session.count('render_index_measurement_evictions')
            if not fits():
                if required:
                    raise RenderIndexServiceError({'key':key,'stage':value.get('stage'),'reason':'required metadata tier is full',
                        'metadata_bytes':self.metadata_bytes,'metadata_limit':self.metadata_disk_limit})
                self.session.count('render_index_metadata_admission_refusals');continue
            selected[path]=(document,required)
            reserved+=size-old_size
            reserved_measurements+=(0 if required else size)-(0 if old_required else old_size)
        if not selected:return set()
        try:
            batch=getattr(self.session.work_budget,'write_metadata_batch',None)
            single=getattr(self.session.work_budget,'write_metadata',None)
            if len(selected)==1 and single is not None:
                path,(document,_)=next(iter(selected.items()))
                single(path,document)
            elif batch is not None:
                batch([(path,document) for path,(document,_) in selected.items()])
            else:
                # Compatibility for older SDK budgets. The ordinary engine
                # uses the batch writer, but either path admits the full write.
                from .storage import write_json
                self.session.work_budget.check(additional=sum(2*len(_packed(d).encode())+4096 for d,_ in selected.values()))
                for path,(document,_) in selected.items():write_json(path,document)
        except (StorageLimitError,OSError) as exc:
            # A bounded multi-file block can have committed earlier objects
            # before a later write failed. Count what is actually on disk;
            # do not grant fictitious capacity or claim an unverified write.
            for path,(document,required) in selected.items():
                try:
                    actual=json.loads(path.read_text(encoding='utf-8'))
                    if actual['scope']==self.scope and actual['sha256']==document['sha256'] and hashlib.sha256(_packed(actual['value']).encode()).hexdigest()==document['sha256']:
                        self._register_metadata(path,required,path.stat().st_size)
                except (OSError,ValueError,TypeError,KeyError):pass
            self.session.count('render_index_metadata_admission_refusals')
            if any(required for _,required in selected.values()):
                raise RenderIndexServiceError({'reason':'required metadata write refused','detail':str(exc)}) from exc
            return set()
        for path,(_,required) in selected.items():self._register_metadata(path,required,path.stat().st_size)
        self.session.count('render_index_metadata_batches')
        return set(selected)

    def _reserve_restoration(self,key,group,ids,stage):
        state=self._read('budget')or{'groups':{},'extra_candidates':0}
        previous=state.setdefault('accepted_metadata_restorations',{})
        if key in previous:
            self.metrics['budget_refusals']+=1
            raise RenderIndexServiceError(dict(key=key,stage=stage,source_ids=ids,
                reason='one accepted-context metadata restoration already used',invalid_result=deepcopy(self.invalid_results.get(key)),
                prior_restoration=deepcopy(previous[key])))
        previous[key]={'group':group,'stage':stage,'source_ids':ids,'seconds':0.,
                       'invalid_result':deepcopy(self.invalid_results.get(key))}
        # This exact canonical context has already passed. It is not another musical
        # candidate. Full producer QA still runs once; old attempts, recovery time and
        # extra-candidate counters stay intact and its actual replay cost is separate.
        self._write('budget',state)

    def _finish_restoration(self,key,seconds):
        state=self._read('budget');state['accepted_metadata_restorations'][key]['seconds']+=seconds
        self._write('budget',state)
        self.metrics['accepted_metadata_restoration_seconds']=self.metrics.get('accepted_metadata_restoration_seconds',0.)+seconds

    def continue_programme(self, additional_candidates, *, reason):
        """Authorize one finite programme block without resetting any local debt.

        Existing namespace, source decisions, per-context limits and audio gates
        stay intact. This is an explicit caller action after the old programme
        envelope was consumed, never an automatic local-search restart.
        """
        if not self.programme_limit_enabled:raise ValueError('The finite automatic selection already uses the programme count for reporting only')
        maximum=max(16,2*len(self.source_identities))
        if isinstance(additional_candidates,bool) or not isinstance(additional_candidates,int) or not 1<=additional_candidates<=maximum:
            raise ValueError('Programme continuation needs a finite block of at most two candidates per source')
        if not isinstance(reason,str) or not reason.strip():
            raise ValueError('Programme continuation needs an explicit authorization reason')
        with self.lock:
            state=deepcopy(self._read('budget') or {'groups':{},'extra_candidates':0})
            used=state['extra_candidates'];previous=self.extra_limit
            if used<previous:
                raise ValueError('The current programme block is not exhausted')
            block={'previous_limit':previous,'new_limit':previous+additional_candidates,
                   'used_at_continuation':used,'additional_candidates':additional_candidates,
                   'reason':reason.strip(),'local_candidates':self.limit,
                   'local_recovery_seconds':self.seconds,'backend_corrections':self.backend_limit}
            state.setdefault('programme_continuation_blocks',[]).append(block)
            self._write('budget',state)
            self.extra_limit=block['new_limit']
            self.session.count('render_index_programme_continuations')
            return deepcopy(block)

    def restore_temporary_state(self,state,*,source_snapshot,previous_index_source,retained_roots=()):
        """Resume an exact temporary index after a metadata-only storage repair.

        Preserve every local budget and reject changed musical implementations.
        Existing artifacts are still independently hashed by _memory_result.
        """
        import ast
        from . import execution as engine_execution
        if self.session.persistent or self.temporary_root is None:raise ValueError('Temporary index state requires a temporary session')
        if state['scope']!=self.scope:raise ValueError('Different programme index scope')
        expected={'candidates':self.limit,'recovery_seconds':self.seconds,'extra_candidates':self.extra_limit,'backend_corrections':self.backend_limit}
        limits=dict(state['limits'])
        if limits.pop('programme_limit_enabled',True)!=self.programme_limit_enabled or limits!=expected:
            raise ValueError('Continuation must preserve every index limit')
        engine=Path(engine_execution.__file__).parent
        from .execution import sha256
        for name,digest in source_snapshot.items():
            if name!='render_index.py' and sha256(engine/name)!=digest:raise ValueError('Musical engine changed during metadata-only index repair: '+name)
        before_bytes=Path(previous_index_source).read_bytes()
        if hashlib.sha256(before_bytes).hexdigest()!=source_snapshot['render_index.py']:raise ValueError('Prior index source snapshot is not exact')
        before=before_bytes.decode('utf-8')
        current_bytes=Path(__file__).read_bytes()
        def functions(tree):
            result={}
            for node in tree.body:
                if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):result[node.name]=ast.dump(node,include_attributes=False)
                elif isinstance(node,ast.ClassDef):
                    for method in node.body:
                        if isinstance(method,(ast.FunctionDef,ast.AsyncFunctionDef)):result[node.name+'.'+method.name]=ast.dump(method,include_attributes=False)
            return result
        if before_bytes!=current_bytes:
            previous=ast.parse(before)
            # Only legacy callers used the direct stage-engine method. Do not
            # rewrite the implementation of _stage_engine itself on re-entry.
            class StageEngineCalls(ast.NodeTransformer):
                def visit_FunctionDef(self,node):
                    if node.name=='_stage_engine':return node
                    return self.generic_visit(node)
                def visit_Call(self,node):
                    node=self.generic_visit(node)
                    if ast.unparse(node)=='self.session.objects.engine_for(stage)':
                        return ast.copy_location(ast.parse('self._stage_engine(stage)',mode='eval').body,node)
                    return node
            a,b=functions(StageEngineCalls().visit(previous)),functions(ast.parse(current_bytes.decode('utf-8')))
            permitted={'RenderIndex.__init__','RenderIndex._read','RenderIndex._write','RenderIndex.cached',
                       'RenderIndex._memory_result','RenderIndex._remember','RenderIndex._reserve',
                       'RenderIndex._finish','RenderIndex._record_accepted_overlap',
                       'RenderIndex.reconcile_accepted_overlap_slots','RenderIndex.restore_temporary_state'}
            for name,value in a.items():
                if name not in permitted and b.get(name)!=value:raise ValueError('Non-storage index function changed: '+name)
        from .storage_budget import validate_storage_path
        for root in retained_roots:
            validate_storage_path(root)
            if not Path(root).is_dir():raise ValueError('Missing retained owned audio root')
        self.retained_artifact_roots=tuple(Path(root).resolve() for root in retained_roots)
        if before_bytes==current_bytes:
            for stage,digest in state['stage_engines'].items():
                if stage in ('clip','overlap') and self.session.objects.engine_for(stage)!=digest:
                    raise ValueError('Stage engine or dependency environment changed before restoration: '+stage)
        self.compatible_stage_engines={k:v for k,v in state['stage_engines'].items() if k in ('clip','overlap')}
        self.baselines=deepcopy(state['baselines']);self.source_identities=deepcopy(state['source_identities'])
        self.metrics.update(deepcopy(state['metrics']))
        with self.lock:
            entries=[]
            for key,value in state['memory'].items():
                if isinstance(value,dict) and value.get('state') in ('accepted','rejected'):
                    entries.append(('accepted',key,deepcopy(value),True))
                    if value.get('state')=='accepted' and value.get('semantic_signature') and not value.get('semantic_source_key'):
                        self._register_semantic_clip(value['semantic_signature'],key)
                self._write_memory(key,deepcopy(value))
            for key,item in state['results'].items():
                # Preserve original immutable witnesses even if the PCM now
                # lives in a retained root. Acceptance still requires hashes.
                entries.append(('result',key,deepcopy(item),item.get('retention')!='measurement'))
            for key,item in state.get('invalid_results',{}).items():
                self.invalid_results[key]=deepcopy(item)
            self._temporary_batch_write(entries)
        self.session.count('render_index_temporary_state_restores')

    def _read(self,key):
        if self.root is None:
            with self.lock:
                if key in self.memory:self.memory.move_to_end(key)
                value=deepcopy(self.memory.get(key))
            return value if value is not None else self._temporary_read('accepted',key)
        try:
            doc=json.loads((self.root/(key+'.json')).read_text(encoding='utf-8'))
            if hashlib.sha256(_packed(doc['value']).encode()).hexdigest()!=doc['sha256']:return None
            return doc['value']
        except(OSError,ValueError,KeyError,TypeError):return None

    def _write(self,key,value):
        if self.temporary_root is not None and isinstance(value,dict):
            if value.get('state')in('accepted','rejected'):
                with self.lock:
                    try:
                        self._temporary_write('accepted',key,value)
                    except RenderIndexServiceError:
                        if not self._write_memory(key,value,essential=True):raise
                        self.memory_only_decisions.add(key)
                        self.session.count('render_index_required_memory_fallbacks')
                    else:self.memory_only_decisions.discard(key)
                    if value.get('state')=='rejected':
                        # A full native replay may reject previously approved
                        # input. Its old result must never outrank that fresh
                        # negative decision, even if an old file reappears.
                        old=self.results.pop(key,None)
                        if old is not None:self.result_bytes-=old['bytes']
                        self.memory_only_results.discard(key)
                        path=self._temporary_path('result',key)
                        path.unlink(missing_ok=True);self._forget_metadata(path)
        if self.root is None:
            self._write_memory(key,value)
            return
        from .storage import write_json
        write_json(self.root/(key+'.json'),{'value':value,'sha256':hashlib.sha256(_packed(value).encode()).hexdigest()})

    def _write_memory(self,key,value,*,essential=False):
        size=len(_packed(value).encode())
        if size>self.memory_limit and key!='budget':return False
        with self.lock:
            if essential:
                pinned=sum(v for k,v in self.memory_sizes.items()
                           if k!=key and (k=='budget' or k in self.memory_only_decisions))
                if pinned+size>self.memory_limit:return False
            if key in self.memory:
                self.memory_bytes-=self.memory_sizes.pop(key);del self.memory[key]
            while self.memory and self.memory_bytes+size>self.memory_limit:
                victim=next((k for k in self.memory if k!='budget' and k not in self.memory_only_decisions),None)
                if victim is None:break
                self.memory_bytes-=self.memory_sizes.pop(victim);del self.memory[victim]
            if key!='budget' and self.memory_bytes+size>self.memory_limit:return False
            self.memory[key]=deepcopy(value);self.memory_sizes[key]=size;self.memory_bytes+=size
            return True

    def _group(self,stage,deps):
        if stage=='clip':
            rows=[deps['record']];ids=[r['id']for r in rows]
            sources=[r.get('provenance',{}).get('source_sha256')or r['path']for r in rows]
        else:
            ids=[deps['transition']['from'],deps['transition']['to']]
            sources=[deps[k].get('source_path',deps[k].get('id',ids[i]))for i,k in enumerate(('outgoing','incoming'))]
        from .execution import key_for
        baseline=key_for({'stage':stage,'sources':sources,'engine':self._stage_engine(stage)})
        neighbours={}
        if stage=='clip':
            for role,key in (('previous','from'),('next','to')):
                edge=deps.get(role)
                if edge:
                    other=edge[key];side='outgoing'if role=='previous'else'incoming'
                    neighbours[role]={'source':self.source_identities.get(other,other),
                        'window':[edge.get(side+'_source_start'),edge.get(side+'_source_end')]}
        group=key_for({'baseline':baseline,'neighbours':neighbours})if neighbours else baseline
        self.baselines[group]=baseline
        return group,ids

    @contextmanager
    def _budget_guard(self):
        from .execution import object_lock
        from contextlib import nullcontext
        with self.lock,object_lock(self.root/'budget.lock')if self.root else nullcontext():yield

    def reconcile_accepted_overlap_slots(self,dependencies,exact_keys):
        """Reclassify proven successes from an explicitly restored legacy overlap ledger."""
        if self.session.persistent or not self.compatible_stage_engines.get('overlap'):
            raise ValueError('Legacy overlap reconciliation requires a restored temporary index')
        keys=set(exact_keys)
        if not keys:
            raise ValueError('Provide the exact accepted overlap decision keys')
        with self._budget_guard():
            group,ids=self._group('overlap',dependencies)
            state=self._read('budget')or{}
            item=state.get('groups',{}).get(group)
            if item is None:
                raise ValueError('No matching historical overlap budget')
            for role,identity in zip(('outgoing','incoming'),ids):
                source=Path(dependencies[role]['source_path'])
                if self.source_identities.get(identity)!=self.session.digest(source):
                    raise ValueError('Legacy overlap source hash does not match the retained source identity')
            credited=set(item.get('accepted_overlap_keys',()))
            newly_accepted=keys-credited
            all_accepted=credited|keys
            if len(all_accepted)>item['attempts']:
                raise ValueError('Historical successful overlaps exceed the original overlap attempts')
            for key in newly_accepted:
                decision=self._read(key)or{}
                if (decision.get('state'),decision.get('stage'),decision.get('source_ids'))!=('accepted','overlap',ids):
                    raise ValueError('The retained overlap decision does not certify this source pair')
                result=self._memory_result(key)or{}
                audited=result.get('transition',{})
                if ([audited.get('from'),audited.get('to')]!=ids
                        or audited.get('quality_gate',{}).get('passed') is not True):
                    raise ValueError('Legacy overlap decision lacks its verified audio result')
            # A legacy aggregate has no per-result timing. Every second is
            # attributable to success only when every counted attempt passed.
            credit_complete=(len(all_accepted)==item['attempts'] and
                             item.get('accepted_overlap_recovery_seconds',0.)<item['recovery_seconds'])
            if credit_complete:
                item['accepted_overlap_recovery_seconds']=item['recovery_seconds']
            if newly_accepted or credit_complete:
                item['accepted_overlap_keys']=sorted(all_accepted)
                self._write('budget',state)
            return len(newly_accepted)

    def _reserve(self,group,ids,stage):
        state=self._read('budget')or{'groups':{},'extra_candidates':0}
        # A changed neighbour needs a fresh local budget, but it remains
        # additional programme work. Seed older ledgers from their source groups.
        baselines=state.setdefault('baseline_groups',list(state['groups']))
        baseline=self.baselines.get(group,group)
        item=state['groups'].setdefault(group,{'attempts':0,'recovery_seconds':0.,'first_seconds':0.})
        state.setdefault('group_baselines',{})[group]=baseline
        extra=baseline in baselines
        # A completed overlap releases only its local failure slot and time.
        # In-flight work counts toward local slots and shared work stays bounded.
        released=len(item.get('accepted_overlap_keys',())) if stage=='overlap' else 0
        success_seconds=item.get('accepted_overlap_recovery_seconds',0.) if stage=='overlap' else 0.
        slots_used=item['attempts']-released
        failure_seconds=max(0.,item['recovery_seconds']-success_seconds)
        local_exhausted=(slots_used>=self.limit or
                         extra and failure_seconds>=max(self.seconds,3*item['first_seconds']))
        programme_exhausted=self.programme_limit_enabled and extra and state['extra_candidates']>=self.extra_limit
        exhausted=local_exhausted or programme_exhausted
        if exhausted:
            self.metrics['budget_refusals']+=1
            raise RenderSearchBudgetExceeded(dict(stage=stage,source_ids=ids,attempts=item['attempts'],
                local_candidate_slots_used=slots_used,accepted_overlap_slots_released=released,
                local_failure_recovery_seconds=failure_seconds,accepted_overlap_recovery_seconds_released=success_seconds,
                kind='local' if local_exhausted else 'programme',
                local_exhausted=local_exhausted,programme_exhausted=programme_exhausted,
                programme_extra_candidates=state['extra_candidates'],recovery_seconds=item['recovery_seconds'],
                limits={'candidates':self.limit,'programme_extra_candidates':self.extra_limit if self.programme_limit_enabled else None,
                        'recovery_seconds':max(self.seconds,3*item['first_seconds'])}))
        item['attempts']+=1
        if baseline not in baselines:baselines.append(baseline)
        if extra:state['extra_candidates']+=1
        self._write('budget',state);return extra

    def _finish(self,group,seconds,extra,*,service=False,already_recorded=False,accepted_overlap_key=None):
        state=self._read('budget');item=state['groups'][group]
        if service:
            if already_recorded:
                if extra:item['recovery_seconds']=max(0.,item['recovery_seconds']-seconds)
                else:item['first_seconds']=0.
            item['attempts']-=1
            item['service_attempts']=item.get('service_attempts',0)+1
            item['service_seconds']=item.get('service_seconds',0.)+seconds
            if extra:state['extra_candidates']-=1
            else:
                baseline=state['group_baselines'][group]
                # Only release the initial reservation if no other actual
                # candidate for that same source baseline is in flight/used.
                if not any(other['attempts'] and state['group_baselines'].get(k)==baseline
                           for k,other in state['groups'].items()):
                    state['baseline_groups'].remove(baseline)
        elif extra:item['recovery_seconds']+=seconds
        else:item['first_seconds']=seconds
        if accepted_overlap_key is not None:
            accepted=item.setdefault('accepted_overlap_keys',[])
            if accepted_overlap_key not in accepted:
                accepted.append(accepted_overlap_key)
                if extra:
                    item['accepted_overlap_recovery_seconds']=item.get('accepted_overlap_recovery_seconds',0.)+seconds
        self._write('budget',state)

    def _semantic_clip_signature(self,deps):
        # This is deliberately separate from the exact decision/rejection key.
        # Only the existing reviewed shared-phase deck proof may ignore named
        # overlap-only fields or the opposite deck's cue metadata.
        if not any(edge and edge.get('mode')=='beatmapped_bass_swap' and
                   edge.get('tempo_technique')=='shared_phase_sync'
                   for edge in (deps.get('previous'),deps.get('next'))):return None
        from .clip_reuse import semantic_dependencies
        from .execution import key_for
        return key_for({'engine':self._stage_engine('clip'),'kind':'shared-phase-own-deck-v1',
                        'dependencies':semantic_dependencies(deps)})

    def _register_semantic_clip(self,signature,key):
        with self.lock:
            self.semantic_clip_keys[signature]=key
            self.semantic_clip_keys.move_to_end(signature)
            while len(self.semantic_clip_keys)>self.semantic_clip_limit:self.semantic_clip_keys.popitem(last=False)

    def _semantic_clip_hit(self,key,saved,signature,ids):
        if signature is None:return None
        with self.lock:
            candidates=[saved.get('semantic_source_key')if saved and saved.get('semantic_signature')==signature else None,
                        self.semantic_clip_keys.get(signature)]
        for old_key in dict.fromkeys(candidates):
            if old_key is None or old_key==key:continue
            old=self._read(old_key)
            if not old or old.get('state')!='accepted' or old.get('stage')!='clip' or old.get('semantic_signature')!=signature:
                continue
            # Only canonical native producer results may be shared. This is
            # not a chain of aliases, and a requested exact rejection always
            # takes precedence before this method is called.
            if old.get('semantic_source_key'):continue
            try:value=self._memory_result(old_key)
            except RenderIndexServiceError:
                # This is an optional shortcut to a different complete native
                # result. A broken shortcut is never proof against the
                # current musical candidate.
                self.session.count('clip_semantic_alias_service_misses');continue
            if value is None and old_key in self.invalid_results:
                self.invalid_results[key]={'kind':'aliased_result_invalid','source_key':old_key,
                    'source_diagnostic':deepcopy(self.invalid_results[old_key])}
            if not isinstance(value,dict) or value.get('previous_transition') or value.get('next_transition'):continue
            alias={'state':'accepted','stage':'clip','source_ids':ids,
                   'semantic_signature':signature,'semantic_source_key':old_key}
            if saved!=alias:
                self._write(key,alias);self.session.count('clip_semantic_aliases_created')
            self._register_semantic_clip(signature,old_key)
            self.invalid_results.pop(key,None)
            self.metrics['accepted_lookups']+=1
            self.session.count('clip_semantic_alias_hits')
            # No overlap acceptance is transferred. The caller still owns
            # the full native/actual overlap and complete-set gates.
            return value
        return None

    def cached(self,original,stage,dependencies,producer,owned):
        from .execution import key_for,object_lock
        from .render import SourceWindowError
        from .transition_quality import TransitionFailure
        if stage in('phrase_repeat','source_controls','source_references','sync_windows',
                     'native_clock','prepared_measurements')and not self.session.persistent:
            identity={'stage':stage,'dependencies':dependencies}
            # Native timing evidence is not just a function of its PCM/map.
            # A different clock/front estimator can produce a different proof
            # on byte-identical input. Temporary resumes must use the same
            # stage implementation as fresh/persistent calls. The old,
            # unversioned measurement keys intentionally cannot be reused.
            if stage in('source_controls','source_references','sync_windows','native_clock'):
                identity['engine']=self._stage_engine(stage)
            key=key_for(identity)
            with self.lock:key_lock=self.key_locks.setdefault(key,threading.RLock())
            with key_lock:
                known=self._memory_result(key)
                if known is not None:
                    self.session.count(stage+'_index_hits')
                    return known
                value=original(stage,dependencies,producer,owned)
                # These stages return measurements, not generated audio. Their
                # complete content-checked input identity is already in the key;
                # a report's informational source path is not an output artifact.
                self._remember(key,value,metadata_only=stage in(
                    'sync_windows','native_clock','prepared_measurements'),required=False,stage=stage,artifact_roots=(owned,))
                return value
        if stage not in('clip','overlap'):return original(stage,dependencies,producer,owned)
        deps=clip_dependencies(dependencies)if stage=='clip'else dependencies
        canonical=deps
        if stage=='overlap'and deps.get('transition',{}).get('mode')=='beatmapped_bass_swap':
            from .overlap_identity import dependencies as overlap_dependencies
            with self.signal_lock:canonical=overlap_dependencies(deps,self.session,self.signal_identities)
        key=key_for({'engine':self._stage_engine(stage),'stage':stage,'dependencies':canonical})
        group,ids=self._group(stage,deps)
        from contextlib import nullcontext
        guard=object_lock(self.root/(key+'.lock'))if self.root else nullcontext()
        with self.lock:key_lock=self.key_locks.setdefault(key,threading.RLock())
        with key_lock,guard:
            if not self.session.persistent:
                known=self._memory_result(key)
                if known is not None:
                    self.metrics['accepted_lookups']+=1;return known
            saved=self._read(key)
            if saved and saved.get('state')=='rejected':
                value=saved['error'];evidence=deepcopy(value['evidence'])
                evidence['render_index_replayed_rejection']=True
                self.metrics['replayed_rejections']+=1
                if value['kind']=='source':raise SourceWindowError(value['identity'],value['roles'],value['reason'],evidence)
                raise TransitionFailure(value['outgoing'],value['incoming'],value['reason'],evidence)
            semantic=None
            if stage=='clip' and not self.session.persistent:
                semantic=self._semantic_clip_signature(deps)
                compatible=self._semantic_clip_hit(key,saved,semantic,ids)
                if compatible is not None:return compatible
            if self.session.persistent and saved and saved.get('state')=='accepted'and saved.get('cache_key'):
                value=self.session.objects.get(stage,saved['cache_key'])
                if value is not None:
                    self.metrics['accepted_lookups']+=1
                    self.session.count('overlap_signal_identity_hits')
                    return value
            restoration=bool(saved and saved.get('state')=='accepted')
            if restoration and key not in self.invalid_results and not self.session.persistent:
                self.invalid_results[key]={'kind':'metadata_missing','key':key}
            production={}
            def produce():
                service=False
                if restoration and self.session.persistent and key not in self.invalid_results:
                    self.invalid_results[key]={'kind':'persistent_artifact_unavailable','key':key}
                with self._budget_guard():
                    if restoration:self._reserve_restoration(key,group,ids,stage)
                    else:extra=self._reserve(group,ids,stage)
                if not restoration:production['extra']=extra
                began=time.monotonic()
                self.metrics['accepted_metadata_restorations' if restoration else 'fresh_candidates']=self.metrics.get('accepted_metadata_restorations' if restoration else 'fresh_candidates',0)+1
                token=_correction_budget.set({'used':0,'maximum':self.backend_limit})if stage=='clip'else None
                try:
                    value=producer()
                    production['returned']=True
                    return value
                except(SourceWindowError,TransitionFailure)as error:
                    if isinstance(error,SourceWindowError):
                        value=dict(kind='source',identity=error.identity,roles=error.roles,
                                   reason=str(error).removeprefix(error.identity+': '),evidence=error.evidence)
                    else:
                        value=dict(kind='transition',outgoing=error.outgoing,incoming=error.incoming,
                                   reason=str(error).removeprefix(error.outgoing+' → '+error.incoming+': '),evidence=error.evidence)
                    try:self._write(key,dict(state='rejected',stage=stage,error=value))
                    except(ValueError,TypeError):pass
                    raise
                except (OSError,MemoryError,RenderIndexServiceError):
                    service=True
                    self.metrics['service_failures']=self.metrics.get('service_failures',0)+1
                    raise
                finally:
                    if token is not None:_correction_budget.reset(token)
                    elapsed=time.monotonic()-began
                    production['seconds']=elapsed
                    deferred=(stage=='overlap' and not restoration and production.get('returned'))
                    production['deferred_overlap_finish']=deferred
                    if not deferred:
                        with self._budget_guard():
                            if restoration:self._finish_restoration(key,elapsed)
                            else:self._finish(group,elapsed,extra,service=service)
                        production['finished']=True
                    self.metrics['producer_seconds']+=elapsed
            # Ordinary stage caching still independently checks every artifact.
            # An accepted index entry alone never approves or returns audio.
            committed=False
            try:
                value=original(stage,deps,produce,owned)
                accepted=dict(state='accepted',stage=stage,source_ids=ids,
                              **({'cache_key':key_for(deps)}if stage=='overlap'and canonical is not deps else {}))
                # The existing proof explicitly excludes a deck that carries
                # transition updates: those updates may be context-specific.
                if semantic is not None and isinstance(value,dict) and not value.get('previous_transition') and not value.get('next_transition'):
                    accepted['semantic_signature']=semantic
                if not self.session.persistent:
                    self._remember(key,value,stage=stage,decision=None if saved==accepted else accepted,artifact_roots=(owned,))
                elif saved!=accepted:self._write(key,accepted)
                committed=True
            except (OSError,MemoryError,RenderIndexServiceError):
                # Admission/capture can fail after a producer returned its
                # candidate. Preserve the observed work but do not deny its
                # exact revalidation as though a new acoustic rejection ran.
                if not restoration and production.get('returned'):
                    if production.get('finished'):
                        with self._budget_guard():
                            self._finish(group,production['seconds'],production['extra'],
                                         service=True,already_recorded=True)
                    else:production['admission_service_failure']=True
                    self.metrics['service_failures']=self.metrics.get('service_failures',0)+1
                raise
            finally:
                # The slot stays reserved while normal acceptance is retained.
                # Settle elapsed and successful time together so overlapping
                # producers never see success provisionally charged as failure.
                if production.get('deferred_overlap_finish'):
                    with self._budget_guard():
                        self._finish(group,production['seconds'],production['extra'],
                                     service=production.get('admission_service_failure',False),
                                     accepted_overlap_key=key if committed else None)
            if accepted.get('semantic_signature'):
                self._register_semantic_clip(accepted['semantic_signature'],key)
            self.metrics['accepted_lookups']+=1
            return value

    def _memory_result(self,key):
        from .execution import sha256
        with self.lock:item=self.results.get(key)
        if item is None:
            item=self._temporary_read('result',key)
            if item is not None:self.session.count('render_index_metadata_disk_hits')
        if item is None:return None
        invalid=[]
        for raw,absolute in item.get('relative_bindings',{}).items():
            try:resolved=Path(raw).resolve()
            except OSError:resolved=None
            if resolved!=Path(absolute):
                invalid.append({'path':raw,'expected_absolute_path':absolute,'actual_absolute_path':str(resolved),
                    'expected_sha256':item['files'][absolute],'reason':'relative artifact binding changed'})
        for path,expected in item['files'].items():
            try:
                # The result stores its original path binding, not a mutable
                # alias. An unexpected symlink/junction redirection is not an
                # approved witness even if it happens to contain equal bytes.
                if Path(path).resolve()!=Path(path):
                    invalid.append({'path':path,'expected_sha256':expected,'reason':'artifact path redirected'})
                    continue
                actual=sha256(path)
            except OSError as exc:
                invalid.append({'path':path,'expected_sha256':expected,'reason':type(exc).__name__})
                continue
            if actual!=expected:invalid.append({'path':path,'expected_sha256':expected,'actual_sha256':actual,'reason':'checksum mismatch'})
        if not invalid:
            with self.lock:
                if self.results.get(key)is item:self.results.move_to_end(key)
                self._touch_metadata(self._temporary_path('result',key))
            return deepcopy(item['value'])
        with self.lock:
            if item.get('retention')!='measurement':
                # Keep the original descriptor and exact expected checksums
                # until a complete native replay has produced a new value.
                diagnostic={'kind':'artifact_invalid','key':key,
                    'descriptor_sha256':hashlib.sha256(_packed(item).encode()).hexdigest(),
                    'witnesses':invalid}
                if key not in self.invalid_results:
                    archive=hashlib.sha256((key+diagnostic['descriptor_sha256']).encode()).hexdigest()
                    self._temporary_write('invalid',archive,{'item':item,'diagnostic':diagnostic},required=True)
                self.invalid_results[key]=diagnostic
                self.session.count('render_index_invalid_accepted_results')
            if self.results.get(key)is item:
                self.result_bytes-=item['bytes'];del self.results[key]
                self.memory_only_results.discard(key)
            if item.get('retention')=='measurement' and self.temporary_root is not None:
                path=self._temporary_path('result',key);path.unlink(missing_ok=True);self._forget_metadata(path)
        return None

    def _remember(self,key,value,*,metadata_only=False,required=True,stage=None,decision=None,artifact_roots=()):
        from .execution import sha256
        files={};relative_bindings={}
        seen=set()
        roots=tuple(Path(p).resolve() for p in (self.session.work,self.session.root,*self.retained_artifact_roots,*artifact_roots))
        canonical_fronts={'canonical_front_attack_templates_path','canonical_initial_front_attack_templates_path',
            'pcm_front_attack_templates_path','native_body_landmark_templates_path',
            'native_estimate_mixture_templates_path','native_estimate_estimated_templates_path'}
        mandatory={'audio_path','aligned_vocal_path','estimate_path','attack_templates_path',
                   'bass_attack_templates_path','initial_front_attack_templates_path','protected_attack_templates_path',
                   'protected_bass_attack_templates_path','drums_path','prepared_path'}|canonical_fronts
        generated={'audio_path','aligned_vocal_path','estimate_path','attack_templates_path',
                   'bass_attack_templates_path','initial_front_attack_templates_path','protected_attack_templates_path',
                   'protected_bass_attack_templates_path'}|canonical_fronts
        missing_canonical_witness=False
        def visit(v,name=None,depth=0):
            nonlocal missing_canonical_witness
            if isinstance(v,dict):
                for name,child in v.items():visit(child,name,depth+1)
            elif isinstance(v,(tuple,list)):
                for child in v:visit(child,name,depth+1)
            elif isinstance(v,(str,Path)):
                try:
                    path=Path(v)
                    # Most report strings are labels, not absolute paths;
                    # skip them before Windows path resolution or file I/O.
                    # Explicit relative artifact fields remain binding for
                    # direct SDK callers with a different validated work root.
                    output_path=name in generated or name=='path' and depth==1 and stage in('clip','overlap')
                    possible_relative=(name=='path' or name in mandatory or
                        bool(isinstance(name,str) and name.endswith('_path')) or '/'in str(v) or '\\'in str(v) or
                        path.suffix.lower()in('.wav','.flac','.npy','.npz','.json','.txt','.aif','.aiff'))
                    if not path.is_absolute() and not possible_relative:return
                    p=path.resolve()
                    if not any(p.is_relative_to(root)for root in roots):
                        # Explicit returned artifact fields may also come from
                        # an older validated, read-only work directory. They
                        # still need an immutable witness, never a new write.
                        if not output_path:return
                    absolute=Path(os.path.abspath(path))
                    if output_path and absolute!=p:
                        raise RenderIndexServiceError({'key':key,'stage':stage,'reason':'required witness path is redirected',
                            'path':str(absolute),'resolved_path':str(p)})
                    if p in seen:
                        if not path.is_absolute():relative_bindings[str(path)]=str(p)
                        return
                    if p.is_file():
                        files[str(p)]=sha256(p);seen.add(p)
                        if not path.is_absolute():relative_bindings[str(path)]=str(p)
                    elif required and (name in mandatory or (name=='path' and depth==1 and stage in('clip','overlap'))):
                        raise RenderIndexServiceError({'key':key,'stage':stage,'reason':'required witness missing at result capture',
                            'path':str(p)})
                    elif name in canonical_fronts:missing_canonical_witness=True
                except(OSError,ValueError) as exc:
                    if required and (name in mandatory or (name=='path'and depth==1 and stage in('clip','overlap'))):
                        raise RenderIndexServiceError({'key':key,'stage':stage,'reason':'required witness unreadable at result capture',
                            'path':str(v),'detail':str(exc)}) from exc
                    if name in canonical_fronts:missing_canonical_witness=True
        if not metadata_only:visit(value)
        # A speculative measurement can be returned to its caller, but must
        # never be indexed as reusable evidence without its exact waveform.
        if missing_canonical_witness:return
        size=len(_packed(value).encode())+len(_packed(files).encode())+len(_packed(relative_bindings).encode())+256
        item={'value':deepcopy(value),'files':files,'bytes':size,
              'retention':'accepted' if required else 'measurement','stage':stage,'relative_bindings':relative_bindings}
        with self.lock:
            entries=[('result',key,item,required)]
            if decision is not None:entries.append(('accepted',key,decision,True))
            pin=False
            try:self._temporary_batch_write(entries)
            except RenderIndexServiceError:
                # If only writing the metadata failed, retain the exact
                # measured value in bounded, non-evicting RAM when it fits.
                # Do not rerun expensive DSP solely to obtain the same data.
                pinned=sum(v['bytes'] for k,v in self.results.items()if k in self.memory_only_results and k!=key)
                if not required or pinned+size>self.result_limit:raise
                if decision is not None:
                    if not self._write_memory(key,decision,essential=True):raise
                    self.memory_only_decisions.add(key)
                pin=True
                self.session.count('render_index_required_memory_fallbacks')
            else:
                self.memory_only_results.discard(key)
                if decision is not None:
                    self.memory_only_decisions.discard(key);self._write_memory(key,decision)
            self.invalid_results.pop(key,None)
            if key in self.results:self.result_bytes-=self.results.pop(key)['bytes']
            while self.results and (self.result_bytes+size>self.result_limit if size<=self.result_limit
                                    else self.result_bytes>self.result_limit):
                victim=next((k for k,v in self.results.items() if v.get('retention')=='measurement' and k not in self.memory_only_results),None)
                if victim is None:
                    if not required and self.result_bytes<=self.result_limit:return
                    victim=next((k for k in self.results if k not in self.memory_only_results),None)
                    if victim is None:return
                self.result_bytes-=self.results.pop(victim)['bytes']
            if size>self.result_limit:return # the full accepted descriptor remains on disk
            self.results[key]=item;self.result_bytes+=size
            if pin:self.memory_only_results.add(key)


def enable(session,scope,**options):
    if not hasattr(session,'render_index'):session.render_index=RenderIndex(session,scope,**options)
    return session.render_index


def indexed_source_call(stage,function,path,warp,sample_rate,*args,**options):
    """Index exact native-clock/template evidence before expensive stretching.

    Backend results and the actual blend still need their independent audits.
    Both the native PCM and complete initial map participate in the identity.
    """
    if stage not in('source_controls','source_references'):raise ValueError('Unknown native evidence stage')
    from .execution import current,cached
    session=current()
    if session is None or not hasattr(session,'render_index'):
        return function(path,warp,sample_rate,*args,**options)
    def produce():
        result=function(path,warp,sample_rate,*args,**options)
        return {'warp':deepcopy(warp),'result':result}
    value=cached(stage,{'pcm':path,'initial_map':warp,'sample_rate':sample_rate,
        'args':args,'options':options,'function':function.__module__+'.'+function.__qualname__},produce,Path(path).parent)
    warp.clear();warp.update(deepcopy(value['warp']))
    return deepcopy(value['result'])


def cached_phrase_repeat(source,destination,edit,*,context_path):
    """Return the exact repeated PCM and native context without copying it again."""
    from .loops import repeat_file
    from .execution import current,cached
    session=current()
    if not session:return str(destination),repeat_file(source,destination,edit,context_path=context_path)
    if not session.persistent and not hasattr(session,'render_index'):
        return str(destination),repeat_file(source,destination,edit,context_path=context_path)
    recipe={k:v for k,v in edit.items()if k!='native_join_contexts'}
    def produce():
        context=repeat_file(source,destination,edit,context_path=context_path)
        return {'path':str(destination),'context':context}
    value=cached('phrase_repeat',{'source':source,'recipe':recipe},produce,Path(destination).parent)
    # Canonical content-checked context references stabilize the old rebasing tag.
    return value['path'],value['context']
