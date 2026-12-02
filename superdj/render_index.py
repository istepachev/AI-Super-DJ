"""Small content-addressed render decisions; never substitute metadata for PCM QA."""
from copy import deepcopy
from pathlib import Path
import hashlib,json,threading,time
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
                 recovery_seconds=180.,max_extra_candidates=None,max_backend_corrections=3,source_identities=None):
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
        self.memory=OrderedDict();self.memory_sizes={};self.memory_bytes=0;self.memory_limit=16*1024**2
        self.lock=threading.RLock();self.key_locks={}
        self.token=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:20]
        policy=_packed({'candidates':self.limit,'seconds':self.seconds,'extra':self.extra_limit,'backend':self.backend_limit})
        namespace=hashlib.sha256((self.token+self.scope+policy).encode()).hexdigest()[:20]
        self.root=session.root/'ri1'/namespace if session.persistent else None
        self.temporary_root=session.work/'render-index-metadata'/namespace if not session.persistent else None
        self.metadata_disk_limit=256*1024**2
        self.compatible_stage_engines={};self.retained_artifact_roots=()
        if self.temporary_root is not None:
            from .storage_budget import validate_storage_path
            validate_storage_path(self.temporary_root);session.check_storage();self.temporary_root.mkdir(parents=True,exist_ok=True)
        self.results=OrderedDict();self.result_bytes=0;self.result_limit=32*1024**2
        self.signal_identities=OrderedDict()
        self.signal_lock=threading.RLock()
        self.metrics=session.metrics.setdefault('render_index',{'fresh_candidates':0,'replayed_rejections':0,'accepted_lookups':0,'producer_seconds':0.,'budget_refusals':0})

    def _stage_engine(self,stage):
        return self.compatible_stage_engines.get(stage) or self.session.objects.engine_for(stage)

    def _temporary_path(self,kind,key):
        import re
        if kind not in ('accepted','result'):raise ValueError('Invalid temporary metadata kind')
        if not re.fullmatch('[0-9a-f]{64}',key):key=hashlib.sha256(key.encode()).hexdigest()
        return self.temporary_root/(kind+'-'+key+'.json')

    def _temporary_read(self,kind,key):
        if self.temporary_root is None:return None
        try:
            document=json.loads(self._temporary_path(kind,key).read_text(encoding='utf-8'))
            value=document['value']
            if document['scope']!=self.scope or hashlib.sha256(_packed(value).encode()).hexdigest()!=document['sha256']:return None
            return value
        except(OSError,ValueError,KeyError,TypeError):return None

    def _temporary_write(self,kind,key,value):
        with self.lock:return self._temporary_write_locked(kind,key,value)

    def _temporary_write_locked(self,kind,key,value):
        if self.temporary_root is None:return
        from .storage import write_json
        from .storage_budget import StorageLimitError
        path=self._temporary_path(kind,key)
        packed=_packed(value).encode()
        # Only metadata is retained in owned temporary work. No audio/cache policy changes.
        if len(packed)>self.result_limit:return
        candidates=sorted(self.temporary_root.glob('result-*.json'),key=lambda p:p.stat().st_mtime)
        total=sum(p.stat().st_size for p in self.temporary_root.glob('*.json'))
        for victim in candidates:
            if total+2*len(packed)+4096<=self.metadata_disk_limit:break
            if victim!=path:
                total-=victim.stat().st_size;victim.unlink()
        if total+2*len(packed)+4096>self.metadata_disk_limit:return
        try:self.session.work_budget.check(additional=2*len(packed)+4096)
        except StorageLimitError:
            # An optional metadata object may be skipped; an actual overflow still raises.
            self.session.check_storage();self.session.count('render_index_metadata_admission_refusals');return
        write_json(path,{'scope':self.scope,'sha256':hashlib.sha256(packed).hexdigest(),'value':value})

    def _reserve_restoration(self,key,group,ids,stage):
        state=self._read('budget')or{'groups':{},'extra_candidates':0}
        previous=state.setdefault('accepted_metadata_restorations',{})
        if key in previous:
            self.metrics['budget_refusals']+=1
            raise RenderSearchBudgetExceeded(dict(stage=stage,source_ids=ids,reason='one accepted-context metadata restoration already used'))
        previous[key]={'group':group,'stage':stage,'source_ids':ids,'seconds':0.}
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
        if state['limits']!=expected:raise ValueError('Continuation must preserve every index limit')
        engine=Path(engine_execution.__file__).parent
        from .execution import sha256
        for name,digest in source_snapshot.items():
            if name!='render_index.py' and sha256(engine/name)!=digest:raise ValueError('Musical engine changed during metadata-only index repair: '+name)
        before_bytes=Path(previous_index_source).read_bytes()
        if hashlib.sha256(before_bytes).hexdigest()!=source_snapshot['render_index.py']:raise ValueError('Prior index source snapshot is not exact')
        before=before_bytes.decode('utf-8')
        previous=ast.parse(before.replace('self.session.objects.engine_for(stage)','self._stage_engine(stage)'))
        current=ast.parse(Path(__file__).read_text(encoding='utf-8'))
        def functions(tree):
            result={}
            for node in tree.body:
                if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):result[node.name]=ast.dump(node,include_attributes=False)
                elif isinstance(node,ast.ClassDef):
                    for method in node.body:
                        if isinstance(method,(ast.FunctionDef,ast.AsyncFunctionDef)):result[node.name+'.'+method.name]=ast.dump(method,include_attributes=False)
            return result
        a,b=functions(previous),functions(current)
        permitted={'RenderIndex.__init__','RenderIndex._read','RenderIndex._write','RenderIndex.cached','RenderIndex._memory_result','RenderIndex._remember'}
        for name,value in a.items():
            if name not in permitted and b.get(name)!=value:raise ValueError('Non-storage index function changed: '+name)
        from .storage_budget import validate_storage_path
        for root in retained_roots:
            validate_storage_path(root)
            if not Path(root).is_dir():raise ValueError('Missing retained owned audio root')
        self.retained_artifact_roots=tuple(Path(root).resolve() for root in retained_roots)
        self.compatible_stage_engines={k:v for k,v in state['stage_engines'].items() if k in ('clip','overlap')}
        self.baselines=deepcopy(state['baselines']);self.source_identities=deepcopy(state['source_identities'])
        self.metrics.update(deepcopy(state['metrics']))
        for key,value in state['memory'].items():self._write(key,deepcopy(value))
        for key,item in state['results'].items():
            # Preserve original integrity witnesses even when retained artifacts are
            # outside the newly created work directory. Never approve missing PCM.
            if item['bytes']<=self.result_limit:self._temporary_write('result',key,deepcopy(item))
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
            if value.get('state')=='accepted':self._temporary_write('accepted',key,value)
            elif value.get('state')=='rejected':self._temporary_path('accepted',key).unlink(missing_ok=True)
        if self.root is None:
            size=len(_packed(value).encode())
            if size>self.memory_limit and key!='budget':return
            with self.lock:
                if key in self.memory:
                    self.memory_bytes-=self.memory_sizes.pop(key);del self.memory[key]
                while self.memory and self.memory_bytes+size>self.memory_limit:
                    victim=next((k for k in self.memory if k!='budget'),None)
                    if victim is None:break
                    self.memory_bytes-=self.memory_sizes.pop(victim);del self.memory[victim]
                self.memory[key]=deepcopy(value);self.memory_sizes[key]=size;self.memory_bytes+=size
            return
        from .storage import write_json
        write_json(self.root/(key+'.json'),{'value':value,'sha256':hashlib.sha256(_packed(value).encode()).hexdigest()})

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

    def _reserve(self,group,ids,stage):
        state=self._read('budget')or{'groups':{},'extra_candidates':0}
        # A changed neighbour needs a fresh local budget, but it remains
        # additional programme work. Seed older ledgers from their source groups.
        baselines=state.setdefault('baseline_groups',list(state['groups']))
        baseline=self.baselines.get(group,group)
        item=state['groups'].setdefault(group,{'attempts':0,'recovery_seconds':0.,'first_seconds':0.})
        extra=baseline in baselines
        exhausted=(item['attempts']>=self.limit or(extra and(item['recovery_seconds']>=max(self.seconds,3*item['first_seconds'])or state['extra_candidates']>=self.extra_limit)))
        if exhausted:
            self.metrics['budget_refusals']+=1
            raise RenderSearchBudgetExceeded(dict(stage=stage,source_ids=ids,attempts=item['attempts'],
                recovery_seconds=item['recovery_seconds'],limits={'candidates':self.limit,'programme_extra_candidates':self.extra_limit}))
        item['attempts']+=1
        if baseline not in baselines:baselines.append(baseline)
        if extra:state['extra_candidates']+=1
        self._write('budget',state);return extra

    def _finish(self,group,seconds,extra):
        state=self._read('budget');item=state['groups'][group]
        if extra:item['recovery_seconds']+=seconds
        else:item['first_seconds']=seconds
        self._write('budget',state)

    def cached(self,original,stage,dependencies,producer,owned):
        from .execution import key_for,object_lock
        from .render import SourceWindowError
        from .transition_quality import TransitionFailure
        if stage in('phrase_repeat','source_controls','source_references','sync_windows',
                     'native_clock','prepared_measurements')and not self.session.persistent:
            key=key_for({'stage':stage,'dependencies':dependencies})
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
                    'sync_windows','native_clock','prepared_measurements'))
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
            if self.session.persistent and saved and saved.get('state')=='accepted'and saved.get('cache_key'):
                value=self.session.objects.get(stage,saved['cache_key'])
                if value is not None:
                    self.metrics['accepted_lookups']+=1
                    self.session.count('overlap_signal_identity_hits')
                    return value
            restoration=not self.session.persistent and bool(saved and saved.get('state')=='accepted')
            def produce():
                with self._budget_guard():
                    if restoration:self._reserve_restoration(key,group,ids,stage)
                    else:extra=self._reserve(group,ids,stage)
                began=time.monotonic()
                self.metrics['accepted_metadata_restorations' if restoration else 'fresh_candidates']=self.metrics.get('accepted_metadata_restorations' if restoration else 'fresh_candidates',0)+1
                token=_correction_budget.set({'used':0,'maximum':self.backend_limit})if stage=='clip'else None
                try:return producer()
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
                finally:
                    if token is not None:_correction_budget.reset(token)
                    elapsed=time.monotonic()-began
                    with self._budget_guard():
                        if restoration:self._finish_restoration(key,elapsed)
                        else:self._finish(group,elapsed,extra)
                    self.metrics['producer_seconds']+=elapsed
            # Ordinary stage caching still independently checks every artifact.
            # An accepted index entry alone never approves or returns audio.
            value=original(stage,deps,produce,owned)
            if not self.session.persistent:self._remember(key,value)
            accepted=dict(state='accepted',stage=stage,source_ids=ids,
                          **({'cache_key':key_for(deps)}if stage=='overlap'and canonical is not deps else {}))
            if saved!=accepted:self._write(key,accepted)
            self.metrics['accepted_lookups']+=1
            return value

    def _memory_result(self,key):
        from .execution import sha256
        with self.lock:item=self.results.get(key)
        if item is None:
            item=self._temporary_read('result',key)
            if item is not None:self.session.count('render_index_metadata_disk_hits')
        if item is None:return None
        try:valid=all(sha256(path)==digest for path,digest in item['files'].items())
        except OSError:valid=False
        if valid:
            with self.lock:
                if self.results.get(key)is item:self.results.move_to_end(key)
            return deepcopy(item['value'])
        with self.lock:
            if self.results.get(key)is item:
                self.result_bytes-=item['bytes'];del self.results[key]
        if self.temporary_root is not None:self._temporary_path('result',key).unlink(missing_ok=True)
        return None

    def _remember(self,key,value,*,metadata_only=False):
        from .execution import sha256
        files={}
        def visit(v):
            if isinstance(v,dict):
                for child in v.values():visit(child)
            elif isinstance(v,(tuple,list)):
                for child in v:visit(child)
            elif isinstance(v,(str,Path)):
                try:
                    p=Path(v).resolve()
                    if p.is_file()and any(p.is_relative_to(root)for root in (self.session.work,self.session.root,*self.retained_artifact_roots)):
                        files[str(p)]=sha256(p)
                except(OSError,ValueError):pass
        if not metadata_only:visit(value)
        size=len(_packed(value).encode())
        item={'value':deepcopy(value),'files':files,'bytes':size}
        if size>self.result_limit:return
        self._temporary_write('result',key,item)
        with self.lock:
            if key in self.results:self.result_bytes-=self.results.pop(key)['bytes']
            while self.results and self.result_bytes+size>self.result_limit:
                _,old=self.results.popitem(last=False);self.result_bytes-=old['bytes']
            self.results[key]=item;self.result_bytes+=size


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
