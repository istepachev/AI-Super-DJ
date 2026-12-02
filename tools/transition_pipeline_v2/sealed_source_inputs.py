"""Historical source-preparation evidence after a prefix has been sealed.

This module deliberately does not pretend a deleted PCM file still exists.
Only the old content identifier can be used, in the exact metadata contexts
which are already bound to the immutable completed prefix. A physical reader
or a missing clock/result cache is a service stop, never another DSP attempt.
"""
from contextlib import contextmanager,ExitStack
from contextvars import ContextVar
from pathlib import Path
from copy import deepcopy
import hashlib,json

_authorized=ContextVar('sealed_source_metadata_context',default=frozenset())
_active=None


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def retired_files(root):
    root=Path(root);path=root/'SEALED_SOURCE_INPUT_RETIREMENT.json'
    if not path.is_file():return{}
    raw=path.read_bytes();receipt=json.loads(raw);receipt_hash=hashlib.sha256(raw).hexdigest();files={}
    for log in root.glob('SEALED_SOURCE_INPUT_RETIREMENT_*.jsonl'):
        pending={}
        for line in log.open(encoding='utf8'):
            row=json.loads(line)
            if row['event']=='before_retirement':
                assert row['receipt_sha256']==receipt_hash and row['accepted_mixture_preserved'] is True;pending[row['target']['archive']]=row['target']
            elif row['event']=='retired_preparation':
                target=pending.pop(row['archive']);assert target['bytes']==row['bytes']
                for key in target['rows']:
                    assert not Path(key).is_file();files[key]=receipt['files'][key]['sha256']
    if set(files)!=set(receipt['files']):raise RuntimeError('Incomplete sealed source retirement, no continuation permitted')
    return files


def configure(history):
    global _active
    assert history is None or retired_files(history.root)=={k:v['sha256']for k,v in history.files.items()}
    _active=history


def historical_digest(path,owner,expected=None):
    if _active is None or not _active.is_historical(path):return None
    row=_active.files[str(Path(path))]
    if row['source']!=owner:_active.seal.stop('historical source owner mismatch')
    return _active.historical_digest(path,expected)


class History:
    def __init__(self,root,receipt,seal):
        self.root=Path(root);self.receipt=receipt;self.seal=seal;self.files=receipt['files'];self.ids=set(seal.source_ids)
        if receipt['prefix_pcm_sha256']!=sha(self.root/'SEQUENTIAL_PREFIX_PCM_CHECKPOINT.json'):raise RuntimeError('Historical PCM proof changed')
        if receipt['voice_seal_sha256']!=sha(self.root/'SEALED_VOICE_REGION_CAPTURE.json'):raise RuntimeError('Historical source prefix differs')
        for path,row in self.files.items():
            if not Path(path).is_relative_to(self.root/'working')or row['source']not in self.ids or not row['verified_full_original_bytes'] or len(row['sha256'])!=64 or row['bytes']<=0:raise RuntimeError('Invalid historical source byte proof')
    def is_historical(self,path):
        return isinstance(path,(str,Path)) and str(Path(path)) in self.files
    def historical_digest(self,path,expected=None):
        item=self.files.get(str(Path(path)))
        if item is None:return None
        if expected is not None and expected!=item['sha256']:self.seal.stop('historical source preparation identity mismatch')
        return item['sha256']
    @contextmanager
    def allow(self,ids):
        token=_authorized.set(_authorized.get()|frozenset(ids))
        try:yield
        finally:_authorized.reset(token)
    def assert_source(self,identity,record=None,prepared=None):
        if identity not in self.ids:self.seal.stop('unsealed source requests historical preparation')
        historical=self.seal.receipt['binding'];saved=next(x for x in historical['records']if x['id']==identity)
        from native_store import plain
        if record is not None and plain(record)!=saved:self.seal.stop('sealed source record changed')
        if prepared is not None and plain(prepared)!=historical['prepared'][identity]:self.seal.stop('sealed source preparation metadata changed')
    def filter_native(self,item,filtered):
        c=item['value']['clip'];paths=[p for p in filtered['files']if self.is_historical(p)]
        if not paths:return filtered
        self.assert_source(c['id'])
        for p in paths:
            row=self.files[p]
            if row['source']!=c['id'] or item['files'][p]!=row['sha256']:self.seal.stop('native result uses a different historical preparation')
        return {**filtered,'files':{k:v for k,v in filtered['files'].items()if k not in paths}}

    def physical_signature(self,original,deps,session,*args,**kwargs):
        identity=deps['record']['id']
        if identity not in self.ids:return original(deps,session,*args,**kwargs)
        # Decoration can add reviewed effect metadata to the record; original
        # input identity and the final native receipt still have to match.
        self.assert_source(identity,prepared=deps.get('prepared'))
        with self.allow([identity]):return original(deps,session,*args,**kwargs)

    @contextmanager
    def installed(self,session):
        import superdj.execution as execution
        import readonly_clock_cache,readonly_native,native_store,source_context,result_archive
        old_identity=execution.identity;old_digest=session.digest;old_ensure=result_archive.ensure
        old_clock=readonly_clock_cache.lookup;old_terminal=source_context.terminal_key;old_sig=readonly_native.physical_signature
        history=self
        def identity(value):
            if history.is_historical(value):
                row=history.files[str(Path(value))]
                return dict(sha256=row['sha256'],bytes=row['bytes'])
            return old_identity(value)
        def digest(path):
            if history.is_historical(path):
                row=history.files[str(Path(path))]
                if row['source'] not in _authorized.get():history.seal.stop('physical digest requested retired source preparation')
                return row['sha256']
            return old_digest(path)
        def ensure(path,*a,**kw):
            if history.is_historical(path):history.seal.stop('physical read requested retired source preparation')
            return old_ensure(path,*a,**kw)
        def clock(store,deps):
            path=deps['path']
            if not history.is_historical(path):return old_clock(store,deps)
            with history.allow([history.files[str(Path(path))]['source']]):value=old_clock(store,deps)
            if value is readonly_clock_cache.MISS:history.seal.stop('no exact original native clock measurement for retired preparation')
            return value
        def terminal(plan,rows,files,pair,controls,digest):
            ids=set(pair)&history.ids
            if not ids:return old_terminal(plan,rows,files,pair,controls,digest)
            if not history.seal.is_pair(pair):history.seal.stop('unsealed transition requests historical source geometry')
            for i in ids:history.assert_source(i,next(r for r in rows if r['id']==i),files[i])
            with history.allow(ids):return old_terminal(plan,rows,files,pair,controls,digest)
        def sig(deps,owner,*a,**kw):return history.physical_signature(old_sig,deps,owner,*a,**kw)
        execution.identity=identity;session.digest=digest;result_archive.ensure=ensure;readonly_clock_cache.lookup=clock;source_context.terminal_key=terminal;readonly_native.physical_signature=sig
        try:yield
        finally:
            execution.identity=old_identity;session.digest=old_digest;result_archive.ensure=old_ensure;readonly_clock_cache.lookup=old_clock;source_context.terminal_key=old_terminal;readonly_native.physical_signature=old_sig
