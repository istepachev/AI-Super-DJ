"""One production activation for the reviewed V3 matrix and old head ceiling.

Run only in the new isolated engine, under its existing admission and lease.
A kernel mismatch is explicit instead of silently turning off the optimization.
An optional metadata store admission failure retains the RAM-only matrix.
"""
from collections import Counter
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
import sqlite3
import time


def install(root, *, admission,lease,stack,write,implementation_sha256):
    from superdj import render,sync
    from superdj_rebuild.errors import ServiceBlocked
    import finite_search,geometry_base,renderer_factory,candidate_pacing_memo,source_chapter_bounds,invariant_capacity_prechecks
    import cue_matrix,pair_geometry_v3,incoming_nominal_ceiling as ceiling
    from combined_cue_prechecks import install_incoming
    V=Path(root).resolve()
    if Path(finite_search.__file__).parent.resolve()!=V or Path(cue_matrix.__file__).parent.resolve()!=V:
        raise RuntimeError('V3 matrix must use the exact isolated engine files')
    # Check before allocating an optional store. No mechanical repin.
    contract=dict(baseline=V/'pair_geometry_v3_baseline.py',journal_transform_source=Path(__file__).with_name('verdict_journal_v3.py'),projection_baseline=V/'pair_geometry_v3_projection_baseline.py')
    pin=pair_geometry_v3.verify_contract(cue_matrix,finite_search,geometry_base,renderer_factory,candidate_pacing_memo,render,sync,**contract)
    metrics=Counter();state=None
    try:state=pair_geometry_v3.open_admitted_store(V,admission,lease,cue_matrix,render)
    except (ServiceBlocked,sqlite3.Error,OSError):metrics['optional_persistent_store_unavailable']+=1
    if state is not None:stack.callback(state.close)
    original_preview=renderer_factory.preview;inside=ContextVar('v3_numeric_preview',default=False)
    @wraps(original_preview)
    def preview(*a,**kw):
        kind='neighbor_preview' if inside.get() else 'full_preview';began=time.perf_counter_ns();metrics[kind+'_calls']+=1
        try:return original_preview(*a,**kw)
        finally:metrics[kind+'_nanoseconds']+=time.perf_counter_ns()-began
    renderer_factory.preview=preview
    stack.callback(setattr,renderer_factory,'preview',original_preview)
    matrix=pair_geometry_v3.install(finite_search,geometry_base,renderer_factory,candidate_pacing_memo,render,sync,
        upstream=cue_matrix,store=state,**contract)
    check=matrix.check
    @wraps(check)
    def measured(*a,**kw):
        metrics['queries']+=1;tick=time.perf_counter_ns();token=inside.set(True)
        try:
            value=check(*a,**kw);metrics['exact_rejects'if value is not None else'continued_original']+=1;return value
        finally:metrics['matrix_nanoseconds']+=time.perf_counter_ns()-tick;inside.reset(token)
    matrix.check=measured
    incoming=install_incoming(finite_search.FiniteSearch,source_chapter_bounds,invariant_capacity_prechecks,V,geometry_base.CAT)
    if not incoming:raise RuntimeError('Reviewed incoming nominal ceiling pin mismatch; do not silently revert')
    def results():
        return {'matrix_installed':True,'incoming_ceiling_installed':True,'matrix_revision':pin,'numeric_matrix':dict(matrix.metrics),'incoming_ceiling':dict(ceiling.METRICS),'measured_call_metrics':dict(metrics),'persistent_store_enabled':state is not None,'no_acoustic_approval_from_geometry':True}
    def report():
        try:write('CUE_MATRIX_V3_EPOCH_'+implementation_sha256[:16]+'.json',results())
        except OSError:pass # actual original service error remains authoritative
    stack.callback(report)
    return results
