"""Install the pinned common CUE matrix and independent exact head ceiling.

The existing selector and whole-program preview remain authoritative. The
combination deliberately does not modify finite_search.candidate or its file:
the matrix's full-file pins and the ceiling's exact selector AST stay intact.
"""
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from collections import Counter
import hashlib,time,sqlite3

_search=ContextVar('exact_incoming_ceiling_search',default=None)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def has_edited_timeline(record):
    return bool(record.get('timeline_edit') or record.get('timeline_edits') or record.get('projected_loop'))

def install_incoming(cls,bounds,invariants,engine,catalogue):
    import incoming_nominal_ceiling as ceiling
    if not ceiling.enabled(engine,catalogue):return False
    original_refusal=bounds.refusal;original_select=cls._select;original_retained=invariants.retained
    @wraps(original_refusal)
    def refusal(plan,rows,pair,node,controls,**kwargs):
        search=_search.get()
        # An interrupted active musical slot must resume exactly. Never free
        # it or synthesize an earlier refusal using a new implementation.
        if search is not None and search._book(pair).state.get('active') is None:
            current=next(r for r in rows if r['id']==pair[1])
            if not has_edited_timeline(current):
                result=ceiling.refusal(engine,catalogue,plan,rows,pair,node,controls)
                if result is not None:
                    ceiling.METRICS['proved_variant_ineligible']+=1
                    return result
        return original_refusal(plan,rows,pair,node,controls,**kwargs)
    @wraps(original_select)
    def select(self,*args,**kwargs):
        token=_search.set(self)
        try:return original_select(self,*args,**kwargs)
        finally:_search.reset(token)
    @wraps(original_retained)
    def retained(search,*args,**kwargs):
        token=_search.set(search)
        try:return original_retained(search,*args,**kwargs)
        finally:_search.reset(token)
    bounds.refusal=refusal;cls._select=select;invariants.retained=retained
    return True

def install(root,*,admission,lease,stack,write,implementation_sha256):
    from superdj import render,sync
    from superdj_rebuild.errors import ServiceBlocked
    import finite_search,geometry_base,renderer_factory,candidate_pacing_memo,source_chapter_bounds,invariant_capacity_prechecks
    import cue_matrix,incoming_nominal_ceiling as ceiling
    V=Path(root).resolve();assert Path(finite_search.__file__).parent==V and Path(cue_matrix.__file__).parent==V
    original_preview=renderer_factory.preview;inside=ContextVar('cue_matrix_numeric_only',default=False);metrics=Counter();state=None
    @wraps(original_preview)
    def preview(*args,**kwargs):
        kind='neighbor_preview'if inside.get()else'full_preview';began=time.perf_counter_ns();metrics[kind+'_calls']+=1
        try:return original_preview(*args,**kwargs)
        finally:metrics[kind+'_nanoseconds']+=time.perf_counter_ns()-began
    renderer_factory.preview=preview
    # Optional metadata only. Original resource admission remains necessary;
    # reserve its bounded DB and possible rollback journal before any write.
    try:
        lease.verify();path=admission.workspace.path('cue_matrix_proofs.sqlite')
        if path.parent!=V or path.resolve()!=path:raise RuntimeError('Matrix metadata path left own root')
        for p in (path,*path.parents):
            if p.exists()and getattr(p.lstat(),'st_file_attributes',0)&0x400:raise RuntimeError('Matrix metadata path is a reparse point')
            if p==V:break
        admission('exact_cue_matrix_optional_metadata',dict(maximum_new_bytes=129*1024**2,peak_ram_bytes=32*1024**2,finishing_bytes=0))
        state=cue_matrix.ProofStore(path)
    except (ServiceBlocked,sqlite3.Error,OSError) as exc:
        metrics['optional_persistent_store_unavailable']+=1
    matrix=cue_matrix.install(finite_search,geometry_base,renderer_factory,candidate_pacing_memo,render,sync,store=state)
    if matrix is None:
        renderer_factory.preview=original_preview;metrics['package_pin_or_kernel_mismatch']+=1
        if state is not None:state.close();state=None
    else:
        original_check=matrix.check
        @wraps(original_check)
        def check(plan,rows,files,pair,controls,output,directory,**kwargs):
            # The original package guards singular timeline_edit. The actual
            # retained loop schema also uses plural timeline_edits; defer that
            # complete adjacent-source case to the original path explicitly.
            metrics['combined_queries']+=1
            try:at=plan['order'].index(pair[0]);affected=set(plan['order'][max(0,at-1):at+3])
            except (ValueError,KeyError,IndexError,TypeError):metrics['combined_unknown']+=1;return None
            if any(r['id']in affected and has_edited_timeline(r)for r in rows):
                metrics['unsupported_edited_timeline']+=1;return None
            token=inside.set(True);began=time.perf_counter_ns()
            try:
                value=original_check(plan,rows,files,pair,controls,output,directory,**kwargs)
                metrics['combined_exact_numeric_rejections'if value is not None else'combined_continued_original']+=1
                return value
            finally:metrics['matrix_check_nanoseconds']+=time.perf_counter_ns()-began;inside.reset(token)
        matrix.check=check
    incoming=install_incoming(finite_search.FiniteSearch,source_chapter_bounds,invariant_capacity_prechecks,V,geometry_base.CAT)
    if incoming and state is not None:
        # Commit at completed selector calls, not per CUE or physical slot.
        fn=finite_search.FiniteSearch._select
        @wraps(fn)
        def commit(self,*args,**kwargs):
            try:return fn(self,*args,**kwargs)
            finally:
                try:state.flush()
                except sqlite3.Error:metrics['optional_persistent_store_commit_failed']+=1
        finite_search.FiniteSearch._select=commit
    def results():
        return dict(matrix_installed=matrix is not None,incoming_ceiling_installed=incoming,pinned_matrix_sha256=sha(cue_matrix.__file__),numeric_matrix=dict(matrix.metrics)if matrix is not None else{},incoming_ceiling=dict(ceiling.METRICS),measured_call_metrics=dict(metrics),persistent_store_enabled=state is not None,scope='Nominal exact reasons only; original full geometry and all acoustic/master/export checks retained')
    def finish():
        if state is not None:
            try:state.close()
            except sqlite3.Error:metrics['optional_persistent_store_close_failed']+=1
        # The original failure has already retained its exact audio/ledger.
        # A reporting error cannot convert a service state into a musical one.
        try:write('CUE_MATRIX_EPOCH_'+implementation_sha256[:16]+'.json',results())
        except OSError:pass
    stack.callback(finish)
    return results
