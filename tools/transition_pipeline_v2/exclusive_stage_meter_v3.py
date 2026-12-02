"""Bounded per-stage exclusive/inclusive wall timings; no behavior change."""
from collections import defaultdict, Counter
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
from functools import wraps
import threading
import time


class ExclusiveStageMeter:
    def __init__(self):
        self.active=ContextVar('superdj_v3_exclusive_stage',default=None)
        self.rows=defaultdict(lambda:{'calls':0,'failures':0,'inclusive_ns':0,'exclusive_ns':0,'histogram':Counter()})
        self.lock=threading.RLock()

    @contextmanager
    def span(self,name):
        began=time.perf_counter_ns();thread=threading.get_ident();parent=self.active.get()
        if parent is not None and parent[2]!=thread:parent=None
        frame=[began,0,thread];token=self.active.set(frame);failed=False
        try:yield
        except BaseException:
            failed=True;raise
        finally:
            elapsed=time.perf_counter_ns()-began;self.active.reset(token)
            if parent is not None:parent[1]+=elapsed
            own=max(0,elapsed-frame[1]);bucket=max(0,elapsed).bit_length()
            with self.lock:
                row=self.rows[name];row['calls']+=1;row['failures']+=int(failed)
                row['inclusive_ns']+=elapsed;row['exclusive_ns']+=own;row['histogram'][bucket]+=1

    @contextmanager
    def install(self, bindings):
        originals=[]
        # Install only explicitly named callables. No change of argument,
        # return value or exception; restore after scoped work, even on failure.
        try:
            for obj,attr,name in bindings:
                original=getattr(obj,attr,None)
                if original is None:continue
                if not callable(original):raise TypeError('Instrumentation is not a callable: '+attr)
                def make(fn,label):
                    @wraps(fn)
                    def measured(*a,**kw):
                        with self.span(label):return fn(*a,**kw)
                    return measured
                wrapper=make(original,name);setattr(obj,attr,wrapper);originals.append((obj,attr,original,wrapper))
            yield self
        finally:
            for obj,attr,original,wrapper in reversed(originals):
                if getattr(obj,attr) is not wrapper:raise RuntimeError('Timing scope conflicted with another adapter: '+attr)
                setattr(obj,attr,original)

    def snapshot(self):
        def q(row,fraction):
            n=row['calls'];target=max(1,int(n*fraction+.999999));c=0
            for bucket,v in sorted(row['histogram'].items()):
                c+=v
                if c>=target:return ((1<<bucket)-1)/1e9
            return 0.
        with self.lock:
            return dict(version='exclusive_stage_meter_v3',note='Exclusive per-thread; parallel threads need union before wall aggregation. Histogram quantiles are upper bounds.',stages={name:{'calls':row['calls'],'failures':row['failures'],'inclusive_seconds':row['inclusive_ns']/1e9,'exclusive_seconds':row['exclusive_ns']/1e9,'p50_upper_seconds':q(row,.5),'p95_upper_seconds':q(row,.95)}for name,row in self.rows.items()})


def bindings(search,session,lease):
    import result_archive,task_storage,source_context,superdj_rebuild.dispatch as dispatch,native_store
    return [(search,'_select','selector'),(search,'refresh_terminal_prechecks','terminal_refresh'),
            (search,'candidate','candidate_geometry'),(search,'recompute','geometry_recompute'),
            (lease,'verify','lease_verify'),(lease,'grant','lease_grant'),(dispatch,'check_registry','historical_registry_check'),
            (task_storage,'check','storage_inventory'),(result_archive,'rd','archive_manifest_read'),
            (result_archive,'ensure','exact_archive_restore'),(source_context,'terminal_key','terminal_context_key'),
            (session,'digest','artifact_digest'),(native_store.NativeStore,'get','native_receipt_lookup')]
