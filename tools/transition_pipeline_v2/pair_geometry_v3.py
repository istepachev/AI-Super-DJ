"""Exact local CUE matrix with checked service revisions and reusable metadata.

No audio, no source modification and no acoustic acceptance. The v1 kernels
remain authoritative for geometry; an unknown/positive/missing cell always
continues into the same original full-plan validator and subsequent gates.
Store is optional, bounded and scoped to the admitted caller's scratch root.
"""
from __future__ import annotations

import ast
import base64
from collections import Counter, OrderedDict
from contextvars import ContextVar
from dataclasses import fields, is_dataclass
from functools import wraps
import hashlib
import importlib
import inspect
import json
from pathlib import Path
import sqlite3
import types
import zlib


VERSION = 'pair-geometry-v3.1'
UPSTREAM_SHA = '8afe1e44b2905d293d6529ff869956dc787f0685e4bf7a3a01258170315214bb'
MIX_CONTROLS_SHA = '3b9da1cc5d133b2a3b3010cee7267585fc510e57beddfa3422ce5d6493394211'
PREFIX_SHA = 'f9e99a342f13b915954dbd19208cc6471994d8a845db41e716080feebe779d13'
JOURNAL_TRANSFORM_AST_SHA = '89d21408d5c54c923d000107d3905d004e314d5955634669320d71fb5d26071c'
PROJECTION_BASELINE_SHA = 'a20c42a974f7adf34d1984158c8118480ccec56af4c4456ecd6f5484bbd47ffe'
_scope = ContextVar('pair_geometry_v3', default=None)
MISS = object()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json(value):
    return json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf8')


def _hash(value):
    return hashlib.sha256(value).hexdigest()


def _replace_once(source, old, new):
    if source.count(old)!=1:
        raise ValueError('Historical service revision boundary missing or ambiguous')
    return source.replace(old,new)


def checked_finite_revision(current, baseline, upstream, *, journal_transform_source=None, projection_baseline=None):
    """Only exact pinned file or two reviewed service-only patches are allowed.

    Do not weaken the kernel gate by accepting arbitrary changes to methods
    or an arbitrary new full-file hash. The baseline must be the canonical
    v1 byte witness; the only known differences are reproduced from source.
    """
    original=Path(baseline).read_bytes()
    if _hash(original)!=upstream.FINITE_SHA:
        raise ValueError('Wrong historical finite_search baseline')
    base=original.decode('utf8'); actual=Path(current).read_text('utf8')
    v27=_replace_once(base,
        "     if state['active']['candidate_sha256']!=self.processing[pair]:raise ServiceBlocked('Retained mix-only continuation changed candidate identity',producer_started=False)",
        "     if state['active']['candidate_sha256']!=self.processing[pair]:\n      witness=__import__('completed_source_mix_resume').validate(self.root,saved,pair,state['active'],self.processing[pair])\n      self.note('retained_completed_source_identity_reconciled',pair=list(pair),rank=state['active']['rank'],**witness)\n      self.processing[pair]=state['active']['candidate_sha256'];self.prechecks[pair]['candidate_sha256']=self.processing[pair]")
    v32=_replace_once(v27,
        "      if path.is_file():expected=self.index.session.digest(path)\n      else:",
        "      historical=__import__('sealed_source_inputs').historical_digest(path,i)\n      if historical is not None:expected=historical\n      elif path.is_file():expected=self.index.session.digest(path)\n      else:")
    v32=_replace_once(v32,
        "     f=restored_files[r['id']][k];expected=approved.get(str(Path(f)))\n     from result_archive import ensure",
        "     f=restored_files[r['id']][k];expected=approved.get(str(Path(f)))\n     historical=__import__('sealed_source_inputs').historical_digest(f,r['id'],expected)\n     if historical is not None:\n      if expected is None or historical!=expected:raise ServiceBlocked('Sealed source lacks original preparation identity',producer_started=False)\n      continue\n     from result_archive import ensure")
    variants={'canonical':base,'completed_source_mix_resume_epoch27':v27,'sealed_source_inputs_epoch32':v32}
    matches=[name for name,source in variants.items() if actual==source]
    journal=False
    if not matches and journal_transform_source is not None and projection_baseline is not None:
        tree=ast.parse(Path(journal_transform_source).read_text('utf8'))
        transform=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='transform_fresh_runtime')
        if _hash(ast.dump(transform,include_attributes=False).encode())!=JOURNAL_TRANSFORM_AST_SHA or sha(projection_baseline)!=PROJECTION_BASELINE_SHA:
            raise ValueError('Unreviewed journal transform or service projection baseline')
        ns={};exec(compile(ast.Module(body=[transform],type_ignores=[]),'<reviewed-journal-transform>','exec'),ns)
        actual_projection=Path(current).parent/'projected_switch_integrity.py'
        for name,source in variants.items():
            changed,projection=ns['transform_fresh_runtime'](source,Path(projection_baseline).read_text('utf8'))
            if actual==changed:
                if actual_projection.read_text('utf8')!=projection:raise ValueError('Current projection differs from reviewed journal transform')
                matches.append(name+'+verdict_journal_v3');journal=True
    if len(matches)!=1:
        raise ValueError('Unreviewed finite_search revision; exact geometry adapter disabled')
    # Verify the only AST affected by these exact service patches is the
    # _plan_initial method; candidate/recompute and surrounding ladder remain.
    def stripped(source,ignore_select=False):
        tree=ast.parse(source)
        for node in tree.body:
            if isinstance(node,ast.ClassDef) and node.name=='FiniteSearch':
                for method in node.body:
                    if isinstance(method,ast.FunctionDef) and method.name=='_plan_initial':method.body=[ast.Pass()]
                if ignore_select:node.body=[m for m in node.body if not isinstance(m,ast.FunctionDef) or m.name not in ('_select','_select_core_v3')]
        return ast.dump(tree,include_attributes=False)
    if stripped(base,ignore_select=journal)!=stripped(actual,ignore_select=journal):
        raise ValueError('Reviewed service patch affected a geometry/ladder method')
    return {'revision':matches[0],'canonical_sha256':upstream.FINITE_SHA,'actual_sha256':sha(current),
            'geometry_ast_sha256':_hash(stripped(base,ignore_select=journal).encode()),'only_reviewed_exact_service_changes':True,
            'reviewed_journal_transform':journal}


def verify_contract(upstream, finite, geometry_base, renderer_factory, pacing, stock, sync, *, baseline,journal_transform_source=None,projection_baseline=None):
    """Validate file pins and live callable AST before making any change."""
    root=Path(geometry_base.__file__).parent
    expected={Path(upstream.__file__):UPSTREAM_SHA, Path(geometry_base.__file__):upstream.BASE_SHA,
        root/'frozen_render.py':upstream.FROZEN_SHA,Path(renderer_factory.__file__):upstream.FACTORY_SHA,
        Path(pacing.__file__):upstream.PACING_SHA,root/'chapter_contract.py':upstream.CHAPTER_SHA,
        Path(stock.__file__):upstream.RENDER_SHA,Path(sync.__file__):upstream.SYNC_SHA}
    mismatches=[str(p) for p,d in expected.items() if not p.is_file() or sha(p)!=d]
    if mismatches:raise ValueError('Pinned geometry dependency mismatch: '+', '.join(mismatches))
    revision=checked_finite_revision(finite.__file__,baseline,upstream,journal_transform_source=journal_transform_source,projection_baseline=projection_baseline)
    kernels=(stock._grid,stock._select_window,stock._warp_anchors)
    if any(inspect.unwrap(f) is not f for f in kernels):raise ValueError('Unreviewed wrapper changes a stock geometry kernel')
    runtime=_hash(''.join(inspect.getsource(f) for f in kernels).encode())
    if runtime!=upstream.RUNTIME_KERNEL_SHA:
        raise ValueError('Stock live _grid/_select_window/_warp_anchors kernel changed')
    revision['runtime_kernel_sha256']=runtime
    # Verify actual installed entry points, not merely files. A subclass
    # inheriting the stock functions is allowed; an arbitrary wrapper is not.
    module_tree=ast.parse(Path(finite.__file__).read_text('utf8'))
    cls=next(n for n in module_tree.body if isinstance(n,ast.ClassDef) and n.name=='FiniteSearch')
    import textwrap
    for name in ('candidate','recompute'):
        expected_ast=ast.dump(next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name==name),include_attributes=False)
        fn=getattr(finite.FiniteSearch,name)
        if inspect.unwrap(fn) is not fn or ast.dump(ast.parse(textwrap.dedent(inspect.getsource(fn))).body[0],include_attributes=False)!=expected_ast:
            raise ValueError('Loaded finite_search callable changed: '+name)
    # Actual pacing function controls the scope in which an early negative
    # may replace the original preview. Verify it too before wrapping it.
    expected_run=next(n for n in ast.parse(Path(pacing.__file__).read_text('utf8')).body if isinstance(n,ast.FunctionDef) and n.name=='run')
    if inspect.unwrap(pacing.run) is not pacing.run or ast.dump(ast.parse(textwrap.dedent(inspect.getsource(pacing.run))).body[0],include_attributes=False)!=ast.dump(expected_run,include_attributes=False):
        raise ValueError('Loaded candidate pacing scope changed')
    return revision


class MetadataCodec:
    """Typed, deterministic, data-only encoding; never use pickle loads.

    This preserves numpy dtype, tuple/list distinction and dict insertion order
    because v1's nested binding uses exact Python object representations.
    Only stock numeric _Window instances and v1 exact proof objects are allowed.
    """
    def __init__(self,upstream,stock):
        self.up=upstream;self.stock=stock
        import numpy as np
        self.np=np

    def encode(self,x):
        np=self.np
        if isinstance(x,np.ndarray) or isinstance(x,np.generic):
            a=np.asarray(x);scalar=isinstance(x,np.generic)
            if a.dtype.kind not in 'biuf' or a.size>100000 or not np.isfinite(a).all():raise TypeError('Unsupported numerical metadata')
            return ['s' if scalar else 'a',a.dtype.str,list(a.shape),base64.b64encode(a.tobytes(order='C')).decode('ascii')]
        if x is None or type(x) in (str,int,float,bool):return ['p',x]
        if isinstance(x,self.up.Reject):return ['r',self.encode(vars(x))]
        if isinstance(x,self.stock._Window):return ['w',self.encode({f.name:getattr(x,f.name) for f in fields(x)})]
        if type(x) is tuple:return ['t',[self.encode(v) for v in x]]
        if type(x) is list:return ['l',[self.encode(v) for v in x]]
        if type(x) is dict:
            return ['d',[[self.encode(k),self.encode(v)] for k,v in x.items()]]
        raise TypeError('Unsupported metadata type: '+type(x).__name__)

    def decode(self,x):
        np=self.np;k=x[0]
        if k=='p':return x[1]
        if k in ('s','a'):
            dtype=np.dtype(x[1]);shape=tuple(x[2]);raw=base64.b64decode(x[3],validate=True)
            if dtype.kind not in 'biuf' or len(raw)>100000*dtype.itemsize or any(type(d) is not int or d<0 for d in shape):raise ValueError('Invalid array metadata')
            arr=np.frombuffer(raw,dtype=dtype).reshape(shape).copy()
            if not np.isfinite(arr).all():raise ValueError('Nonfinite numerical metadata')
            return arr[()] if k=='s' else arr
        if k=='t':return tuple(self.decode(v) for v in x[1])
        if k=='l':return [self.decode(v) for v in x[1]]
        if k=='d':return {self.decode(a):self.decode(b) for a,b in x[1]}
        if k=='r':
            value=self.up.Reject(**self.decode(x[1]))
            if value.kind not in {'exact_local_window','exact_local_chapter'}:raise ValueError('Foreign proof type')
            return value
        if k=='w':return self.stock._Window(**self.decode(x[1]))
        raise ValueError('Unknown metadata type')


class ContentStore:
    """First-class local results plus content-addressed shared evidence.

    `:memory:` is safe for offline verification. A filesystem DB requires the
    caller's existing resource admission and a checked work-root destination.
    No previously accepted PCM, attempts, or evidence is deleted or rewritten.
    The SQLite transaction must flush at the selector boundary, before audio.
    """
    def __init__(self,path,upstream,stock,*,maximum_bindings=131072,admit=None):
        if str(path)!=':memory:':
            if admit is None:raise ValueError('Metadata file requires admitted owner scope')
            path=Path(path).resolve();admit(path)
        self.codec=MetadataCodec(upstream,stock)
        self.namespace=_hash(_json([VERSION,sha(__file__),sha(upstream.__file__),upstream.FROZEN_SHA,
            upstream.BASE_SHA,upstream.FINITE_SHA,upstream.RUNTIME_KERNEL_SHA,upstream.RENDER_SHA,
            upstream.SYNC_SHA,upstream.FACTORY_SHA,upstream.PACING_SHA,upstream.CHAPTER_SHA]))
        self.db=sqlite3.connect(str(path),timeout=2.)
        self.db.execute('PRAGMA temp_store=MEMORY')
        size=self.db.execute('PRAGMA page_size').fetchone()[0]
        self.db.execute('PRAGMA max_page_count='+str(max(1,64*1024**2//size)))
        self.db.execute('CREATE TABLE IF NOT EXISTS bodies(ns TEXT, digest TEXT, compressed BLOB, PRIMARY KEY(ns,digest)) WITHOUT ROWID')
        self.db.execute('CREATE TABLE IF NOT EXISTS bindings(ns TEXT,tier TEXT,binding TEXT,digest TEXT,witness TEXT,PRIMARY KEY(ns,tier,binding)) WITHOUT ROWID')
        self.db.commit();self.maximum=maximum_bindings
        self.count=self.db.execute('SELECT count(*) FROM bindings').fetchone()[0]
        self.metrics=Counter();self.pending=0

    def _witness(self,tier,binding,digest):return _hash(_json([self.namespace,tier,binding,digest]))

    def get(self,tier,binding):
        try:
            row=self.db.execute('SELECT b.digest,b.witness,v.compressed FROM bindings b JOIN bodies v ON b.ns=v.ns AND b.digest=v.digest WHERE b.ns=? AND b.tier=? AND b.binding=?',(self.namespace,tier,binding)).fetchone()
            if row is None:return MISS
            digest,witness,compressed=row
            if witness!=self._witness(tier,binding,digest) or len(compressed)>1024**2:raise ValueError('Metadata integrity difference')
            decompressor=zlib.decompressobj();raw=decompressor.decompress(compressed,2*1024**2+1)
            if len(raw)>2*1024**2 or not decompressor.eof or decompressor.unused_data or _hash(raw)!=digest:raise ValueError('Metadata body integrity difference')
            result=self.codec.decode(json.loads(raw))
            self.metrics[tier+'_persistent_hit']+=1
            return result
        except (sqlite3.Error,ValueError,TypeError,KeyError,IndexError,OverflowError,zlib.error):
            self.metrics['bad_or_unavailable_metadata']+=1;return MISS

    def put(self,tier,binding,value):
        if self.count>=self.maximum:self.metrics['bounded_store_full']+=1;return
        try:
            raw=_json(self.codec.encode(value));digest=_hash(raw)
            if len(raw)>2*1024**2:return
            blob=zlib.compress(raw,3)
            if len(blob)>1024**2:return
            cur=self.db.execute('INSERT OR IGNORE INTO bodies VALUES(?,?,?)',(self.namespace,digest,blob))
            self.metrics['new_bodies' if cur.rowcount else 'shared_body_refs']+=1
            cur=self.db.execute('INSERT OR IGNORE INTO bindings VALUES(?,?,?,?,?)',(self.namespace,tier,binding,digest,self._witness(tier,binding,digest)))
            if cur.rowcount:self.count+=1;self.pending+=1
            if self.pending>=256:self.flush()
        except (sqlite3.Error,ValueError,TypeError,OverflowError):self.metrics['store_optional_failure']+=1

    def flush(self):
        try:self.db.commit();self.pending=0
        except sqlite3.Error:
            self.db.rollback();self.pending=0;self.count=self.db.execute('SELECT count(*) FROM bindings').fetchone()[0]
            self.metrics['store_optional_failure']+=1

    def stats(self):
        body=self.db.execute('SELECT count(*),coalesce(sum(length(compressed)),0) FROM bodies WHERE ns=?',(self.namespace,)).fetchone()
        refs=self.db.execute('SELECT count(*) FROM bindings WHERE ns=?',(self.namespace,)).fetchone()[0]
        return dict(body_count=body[0],compressed_body_bytes=body[1],bindings=refs,physical_page_bytes=self.db.execute('PRAGMA page_count').fetchone()[0]*self.db.execute('PRAGMA page_size').fetchone()[0],metrics=dict(self.metrics))

    def close(self):self.flush();self.db.close()


def open_admitted_store(root,admission,lease,upstream,stock):
    """Standard runtime-owned optional DB admission, never an outside path.

    Call only at an existing new-run service boundary after normal lease and
    resource setup. The original workspace admission remains authoritative.
    The caller may catch its explicit service exception and use RAM-only
    `new_matrix(...,store=None)` instead; do not broaden resource limits.
    """
    from superdj.storage_budget import validate_storage_path
    V=Path(root).resolve();lease.verify()
    path=admission.workspace.path('pair_geometry_v3.sqlite')
    if path.parent!=V or path.resolve()!=path:raise RuntimeError('Pair geometry metadata path left its owned engine root')
    for ancestor in (path,*path.parents):
        if ancestor.exists() and getattr(ancestor.lstat(),'st_file_attributes',0)&0x400:
            raise RuntimeError('Pair geometry metadata path is a reparse point')
        if ancestor==V:break
    validate_storage_path(path)
    admission('exact_pair_geometry_v3_metadata',dict(maximum_new_bytes=129*1024**2,peak_ram_bytes=32*1024**2,finishing_bytes=0))
    def admitted(actual):
        if actual!=path:raise RuntimeError('Admitted pair geometry path changed')
    return ContentStore(path,upstream,stock,admit=admitted)


class LocalMemo:
    """Same v1 get API; retain bounded positive and negative local cells."""
    def __init__(self,name,maximum,metrics,store):
        self.name=name;self.maximum=maximum;self.metrics=metrics;self.data=OrderedDict();self.store=store

    def get(self,binding,producer):
        if binding in self.data:
            self.metrics[self.name+'_hit']+=1;self.data.move_to_end(binding);return self.data[binding]
        self.metrics[self.name+'_miss']+=1
        value=self.store.get(self.name,binding) if self.store else MISS
        if value is MISS:
            value=producer()
            if self.store is not None:self.store.put(self.name,binding,value)
        else:self.metrics[self.name+'_persistent_hit']+=1
        self.data[binding]=value
        if len(self.data)>self.maximum:self.data.popitem(last=False);self.metrics[self.name+'_evicted']+=1
        return value


def new_matrix(upstream,stock,sync,preview,*,store=None):
    """Reuse actual original local math; change only cache granularities."""
    if sha(upstream.__file__)!=UPSTREAM_SHA:raise ValueError('Original CUE kernel package changed')
    class PairMatrix(upstream.CueMatrix):
        def check(self,plan,rows,files,pair,controls,output,directory,**kw):
            try:at=plan['order'].index(pair[0]);incident=set(plan['order'][max(0,at-1):at+3])
            except (ValueError,KeyError,TypeError):return None
            if any(r['id'] in incident and any(r.get(k) for k in ('timeline_edit','timeline_edits','projected_loop')) for r in rows):
                self.metrics['unsupported_edited_timeline']+=1;return None
            return super().check(plan,rows,files,pair,controls,output,directory,**kw)
    matrix=PairMatrix(stock,sync,preview,store=None)
    if not matrix.enabled:raise ValueError('Pinned stock kernel invalid')
    for name,attr,size in [('pair_cell','cells',65536),('grid','grids',192),('window','windows',16384),('clock','clock',1024),('neighbor_edge','neighbors',2048),('deck_frames','frames',32768)]:
        setattr(matrix,attr,LocalMemo(name,size,matrix.metrics,store))
    matrix.content_store=store
    return matrix


def candidate_set(matrix,candidates,pair,controls,output,directory,*,oracle=None,floors=None,protected=()):
    """Enumerate/index candidate CUE tuples once per shared geometry context.

    Input is the finite ordered CUE pool generated by the current selector,
    not invented cue positions. The optional unchanged oracle establishes a
    numeric-only feasible set for joint head/tail capacity; without it cells
    not proven impossible remain UNKNOWN, never forced actual-audio attempts.
    """
    for label,plan,rows,files in candidates:
        result=matrix.check(plan,rows,files,pair,controls,output,directory,floors=floors,protected=protected)
        if result is not None:
            yield label,{'state':'REJECT','proof':result.proof(),'audio_accepted':False}
        else:
            reason=oracle(plan,rows,files) if oracle else None
            yield label,{'state':('GEOMETRY_PASS' if reason is None else 'ORIGINAL_REJECT') if oracle else 'UNKNOWN',
                          'reason':reason,'audio_accepted':False}


def _ordinary(node):
    # Exact original registered shared-SYNC geometry families. Newly invented
    # methods (including an experimental echo or phrase swap) remain on the
    # original path until independently qualified on their actual clock.
    methods={'zhilin_selective','zhilin_power','zhilin_legacy','sync_selective','sync_power','sync_legacy',
             'middle_16','middle_8','filtered_short_middle','bass_4beats','gradual_positions','foreground_outgoing',
             'foreground_incoming','instrumental_support','pitch_plus_1','pitch_minus_1','pitch_plus_2','pitch_minus_2',
             'whole_wide_biased','whole_wide_early','whole_wide_balanced','whole_early','whole_late','sequential_drums'}
    return bool(node.get('bars') and node.get('method') in methods)


class BulkPool:
    """Ordered original CUE pool, computed once per exact local geometry.

    The scorer, `bad()` checks, iteration order, IndependentCueFailures and
    audio debt are NOT replaced. A bulk table projects only the matrix's
    necessary negative/UNKNOWN states. An original nominal-prefix proof is
    still checked before using an early negative, preserving failure order.
    Shared ordinary methods may reuse the same table; different scoring axes
    or an actual incident source/map/boundary change obtain a new binding.
    """
    def __init__(self,matrix,upstream,*,mix_module=None,prefix_module=None):
        self.matrix=matrix;self.up=upstream;self.cache=LocalMemo('cue_pool',256,matrix.metrics,matrix.content_store)
        self.mix=mix_module;self.prefix=prefix_module;self._modules_verified=False

    def modules(self):
        if self.mix is None:self.mix=importlib.import_module('adapters_fixed')
        if self.prefix is None:self.prefix=importlib.import_module('nominal_beat_prefix')
        if not self._modules_verified:
            if sha(self.mix.__file__)!=MIX_CONTROLS_SHA or sha(self.prefix.__file__)!=PREFIX_SHA:
                raise ValueError('Unreviewed source prefix or mix-controls kernel: bulk pool disabled')
            import textwrap
            for module,names in ((self.mix,('controls',)),(self.prefix,('proof_for_exact_candidate',))):
                tree=ast.parse(Path(module.__file__).read_text('utf8'))
                for name in names:
                    expected=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
                    fn=getattr(module,name)
                    if inspect.unwrap(fn) is not fn or ast.dump(ast.parse(textwrap.dedent(inspect.getsource(fn))).body[0],include_attributes=False)!=ast.dump(expected,include_attributes=False):
                        raise ValueError('Loaded bulk proof function changed: '+name)
            self._modules_verified=True
        return self.mix,self.prefix

    def template(self,working,pair,node,chosen):
        """Exact checked geometry_base.candidate pre-prefix ordinary path."""
        from copy import deepcopy
        mix,_=self.modules();a,b=pair;at=working['order'].index(a)
        p={**working,'sections':dict(working['sections']),'edges':list(working['edges'])}
        p['sections'][a]=dict(p['sections'][a]);p['sections'][b]=dict(p['sections'][b]);e=deepcopy(p['edges'][at]);p['edges'][at]=e
        c=dict(chosen)
        if node['method']=='whole_wide_biased':c['requested_method']='whole_wide_biased';c['method']='whole_wide_early'
        if not _ordinary(node) or not _ordinary({'method':c['method'],'bars':node['bars']}):return None
        for k in ('overlap_bars','overlap_beats','mid_handoff_bars','bass_handoff_beats','handoff_windows','whole_spectrum_handoff','difficult_transition','native_switch_authority_sha256','finite_terminal_switch'):e.pop(k,None)
        e.update(finite_variant_id=node['variant_id'],mid_energy_mode='auto',transition_policy='sync')
        e['overlap_bars' if node['bars']==1 else 'overlap_beats']=1 if node['bars']==1 else node['bars']*4
        if c['method'] in ('whole_early','whole_late'):
            beats=node['bars']*4;first=4.+(c.get('late_offset_beats',4.) if c['method']=='whole_late' else 0.)
            if min(float(beats),first+32.)-first<1:return None # original method-specific failure still runs
        _,mode,_,extra=mix.controls(c)
        # Pin the complete known possible mix-only output fields. Any new
        # geometrically significant field must go through original selector.
        if set(extra)-{'mid_handoff_bars','bass_handoff_beats','handoff_windows','whole_spectrum_handoff','difficult_transition'}:return None
        e.update(mid_energy_mode=mode,**extra)
        return p,at

    def coords(self,template,pair,outgoing,incoming):
        p,at=template;a,b=pair;e=p['edges'][at]
        e['cue_locks']={'outgoing_end_seconds':outgoing,'incoming_start_seconds':incoming}
        p['sections'][a]['end']=outgoing;p['sections'][b]['start']=incoming
        return p,e

    def prepare(self,search,working,rows,files,pair,node,controls,directory,chosen,pools):
        self.matrix.metrics['cue_pool_requests']+=1
        if not _ordinary(node) or pair in getattr(search,'protected_pairs',()):return None
        from chapter_contract import floor
        try:
            template=self.template(working,pair,node,chosen)
            if template is None:return None
            p,at=template;a,b=pair;edges=p['edges'];incident=p['order'][max(0,at-1):at+3]
            by={r['id']:r for r in rows}
            if any(any(by[i].get(k) for k in ('timeline_edit','timeline_edits','projected_loop')) for i in incident):return None
            # Include all the original matrix's read set, remove only the two
            # varying CUE axes and known mix-only fields. Exact source field
            # signatures are the already pinned v1 render geometry read set.
            geom_edges=[self.up.edge_key(e) for e in edges[max(0,at-1):at+2]]
            geom_edges[0 if at==0 else 1].pop('cue_locks',None)
            sections={a:{k:p['sections'][a].get(k) for k in ('start','maximum_play_seconds')},
                      b:{k:p['sections'][b].get(k) for k in ('end','maximum_play_seconds')}}
            floors={i:floor(search,i) for i in pair};protected=getattr(search,'protected',())
            axes=tuple(tuple(axis) for axis in pools)
            binding=self.up.key('ordered_pool_v3',pair,tuple((i,self.up.record_key(by[i])) for i in incident),geom_edges,sections,
                (at==0,at+1==len(edges)),max(float(r.get('duration',r.get('duration_seconds'))) for r in rows),
                p.get('style'),p.get('constraints'),{k:v for k,v in controls.items() if not callable(v)},
                tuple(i in protected for i in pair),floors,axes)
        except (KeyError,ValueError,TypeError,ImportError):
            self.matrix.metrics['cue_pool_unsupported']+=1;return None
        def produce():
            table={}
            for o in axes[0]:
                for i in axes[1]:
                    trial,_=self.coords(template,pair,o,i)
                    table[(o,i)]=self.matrix.check(trial,rows,files,pair,controls,directory/'geometry-never-produced.wav',directory,floors=floors,protected=protected)
            self.matrix.metrics['cue_pool_cells_materialized']+=len(table)
            return table
        table=self.cache.get(binding,produce)
        self.matrix.metrics['cue_pool_cells_available']+=len(table)
        # Return the exact current template separately (not from persistence).
        return {'binding':binding,'table':table,'template':template,'axes':axes}

    def attempt(self,search,bulk,working,rows,files,pair,node,analyzer,controls,directory,outcue,incue,original,pacing):
        proof=bulk['table'].get((outcue,incue)) if bulk is not None else None
        if proof is not None:
            # The original candidate checks the nominal beat-count interval
            # before recompute. Preserve precedence and exact typed failures.
            trial,edge=self.coords(bulk['template'],pair,outcue,incue)
            _,prefix=self.modules()
            if not hasattr(search,'nominal_prefixes'):
                from superdj import render
                search.nominal_prefixes=prefix.BeatPrefixes(render)
            local=prefix.proof_for_exact_candidate(search.nominal_prefixes,rows,pair,edge,controls)
            from cue_window_refusal import CueWindowRefusal
            if local:
                # Same geometry_base digest (default=str), not the separate
                # strict_ladder JSON digest.
                proof_hash=hashlib.sha256(json.dumps(local,sort_keys=True,separators=(',',':'),ensure_ascii=False,default=str).encode()).hexdigest()
                if hasattr(search,'_candidate_nominal_proofs'):search._candidate_nominal_proofs[proof_hash]=local
                self.matrix.metrics['cue_pool_early_prefix_reject']+=1
                raise CueWindowRefusal(local['reason'],local['source_id'],local['role'],proof_hash)
            if hasattr(search,'_candidate_nominal_proofs'):search._candidate_nominal_proofs[proof.context_sha256]=proof.proof()
            self.matrix.metrics['cue_pool_early_matrix_reject']+=1
            if proof.kind=='exact_local_window':raise CueWindowRefusal(proof.reason,proof.source_id,proof.role,proof.context_sha256)
            raise ValueError(proof.reason)
        self.matrix.metrics['cue_pool_original_candidate']+=1
        return pacing.run(search,original,working,rows,files,pair,node,analyzer,controls,directory)


def install_bulk_candidate(cls,source_path,bulk,pacing):
    """Inject only two exact statements into the existing checked candidate.

    Preserve the original loop and its order, including `bad`, `tested`,
    analyzer fixed CUE selection, typed failure observation, break/continue.
    No live file is edited: the function uses the original class closure
    so zero-argument super() still calls its exact geometry_base parent.
    """
    source=Path(source_path).read_text('utf8');tree=ast.parse(source)
    definition=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='FiniteSearch')
    fn=next(n for n in definition.body if isinstance(n,ast.FunctionDef) and n.name=='candidate')
    class Rewrite(ast.NodeTransformer):
        prepared=0;attempts=0
        def visit_For(self,node):
            node=self.generic_visit(node)
            if not isinstance(node.target,ast.Name) or node.target.id!='outcue':return node
            if ast.unparse(node.iter)!='pools[0]' or len(node.body)<1 or not isinstance(node.body[0],ast.For):return node
            inner=node.body[0]
            for stmt in inner.body:
                if not isinstance(stmt,ast.Try):continue
                for old in stmt.body:
                    if not isinstance(old,ast.Assign) or ast.unparse(old.targets[0])!='found':continue
                    if ast.unparse(old.value)!="__import__('candidate_pacing_memo').run(self, super().candidate, working, rows, files, pair, node, analyzer, controls, directory)":continue
                    old.value=ast.parse('_pair_geometry_v3_bulk_attempt(self, _pair_geometry_v3_table, working, rows, files, pair, node, analyzer, controls, directory, outcue, incue, super().candidate)',mode='eval').body
                    self.attempts+=1
            if self.attempts!=1:raise ValueError('Bulk candidate exact invocation changed')
            init=ast.copy_location(ast.parse('_pair_geometry_v3_table = _pair_geometry_v3_prepare(self, working, rows, files, pair, node, controls, directory, chosen, pools)').body[0],node)
            self.prepared+=1
            return [init,node]
    rewrite=Rewrite();fn=rewrite.visit(fn)
    if (rewrite.prepared,rewrite.attempts)!=(1,1):raise ValueError('Bulk ordered CUE pool boundary changed')
    holder=ast.ClassDef(name='_PairGeometryFunction',bases=[],keywords=[],body=[fn],decorator_list=[])
    ns={};exec(compile(ast.fix_missing_locations(ast.Module(body=[holder],type_ignores=[])),str(source_path),'exec'),ns)
    old=cls.candidate;code=ns['_PairGeometryFunction'].candidate.__code__
    if code.co_freevars!=old.__code__.co_freevars:raise ValueError('Bulk integration changed original class closure')
    globals_=old.__globals__
    if '_pair_geometry_v3_prepare' in globals_ or '_pair_geometry_v3_bulk_attempt' in globals_:raise RuntimeError('Bulk geometry already installed in this module')
    globals_['_pair_geometry_v3_prepare']=bulk.prepare
    globals_['_pair_geometry_v3_bulk_attempt']=lambda *args:bulk.attempt(*args,pacing)
    new=types.FunctionType(code,globals_,old.__name__,old.__defaults__,old.__closure__)
    new.__kwdefaults__=old.__kwdefaults__;new.__doc__=old.__doc__;new.__qualname__=old.__qualname__
    cls.candidate=new
    return {'prepared_pool_site':rewrite.prepared,'original_try_site':rewrite.attempts,'order_and_bad_predicate_untouched':True}


def install(finite,geometry_base,renderer_factory,pacing,stock,sync,*,baseline,upstream=None,store=None,bulk=True,journal_transform_source=None,projection_baseline=None):
    """Opt-in future isolated dispatcher. No live engine modifications here.

    The checked baseline is the sealed historical finite_search.py, not a
    freshly supplied arbitrary digest. Install before constructing search;
    unsupported revisions raise a service diagnostic with exact failed pin.
    """
    upstream=upstream or importlib.import_module('cue_matrix')
    pin=verify_contract(upstream,finite,geometry_base,renderer_factory,pacing,stock,sync,baseline=baseline,journal_transform_source=journal_transform_source,projection_baseline=projection_baseline)
    cls=finite.FiniteSearch
    if getattr(cls,'_cue_matrix_installed',False):raise RuntimeError('Another CUE adapter already installed')
    matrix=new_matrix(upstream,stock,sync,renderer_factory.preview,store=store)
    original_run=pacing.run;original_recompute=cls.recompute
    @wraps(original_run)
    def run(search,function,*args,**kw):
        scope=None
        if len(args)==8:
            pair,node=args[3],args[4]
            if isinstance(node,dict) and isinstance(pair,tuple) and len(pair)==2:
                # The actual stock node always supplies bars. For legacy
                # diagnostic callers that pass only method, known registered
                # methods still scope the matrix; no novel method is guessed.
                if _ordinary({'bars':node.get('bars',1),'method':node.get('method')}):scope=(search,pair)
        token=_scope.set(scope)
        try:return original_run(search,function,*args,**kw)
        finally:_scope.reset(token)
    @wraps(original_recompute)
    def recompute(self,plan,rows,files,output,directory,controls):
        scope=_scope.get()
        if scope is not None and scope[0] is self:
            from chapter_contract import floor
            pair=scope[1]
            result=matrix.check(plan,rows,files,pair,controls,output,directory,protected=self.protected,floors={i:floor(self,i) for i in pair})
            if result is not None:
                proofs=getattr(self,'_candidate_nominal_proofs',None)
                if proofs is not None:proofs[result.context_sha256]=result.proof()
                if result.kind=='exact_local_window':
                    from cue_window_refusal import CueWindowRefusal
                    raise CueWindowRefusal(result.reason,result.source_id,result.role,result.context_sha256)
                raise ValueError(result.reason)
        return original_recompute(self,plan,rows,files,output,directory,controls)
    original_select=cls._select
    @wraps(original_select)
    def select(self,*args,**kw):
        try:return original_select(self,*args,**kw)
        finally:
            if store is not None:store.flush()
    if bulk:
        matrix.bulk_pool=BulkPool(matrix,upstream)
        matrix.bulk_binding=install_bulk_candidate(cls,finite.__file__,matrix.bulk_pool,pacing)
    pacing.run=run;cls.recompute=recompute;cls._select=select
    cls._cue_matrix_installed=True;cls.cue_matrix=matrix;matrix.revision=pin
    return matrix
