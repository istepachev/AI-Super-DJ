"""Atomic compact ladder persistence; no change to the original ladder policy.

New ledgers: immutable .json base + per-pair .v3.sqlite ACID transactions.
Old .wal books remain readable; never upgrade an in-use or completed book.
Proof blobs are losslessly content addressed, verified and shared within a book.
The original OrderedLadder decides every skip, attempt, outcome and extension.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from copy import deepcopy
from functools import wraps
import json
import os
from pathlib import Path
import sqlite3
import sys
from weakref import WeakValueDictionary
import zlib

try:from . import journal as legacy
except ImportError:import journal as legacy

encode,sha=legacy.encode,legacy.sha
JournalIntegrityError=legacy.JournalIntegrityError
HISTORY,MAPS=legacy.HISTORY,legacy.MAPS
REF='\x00v3-ref';LITERAL='\x00v3-literal'
BODY_FIELDS={'evidence','precheck','checks','proof','prior','original','original_evidence','source_timing_evidence',
    'necessary_condition','ceiling','all_source_ceiling_failures','context','facts','steps','native_refusals',
    'exact_nominal_candidate_refusals','current_arithmetic_proofs','final_attack','warp','previous_steps','risk',
    'hard_rejections','missing_required','unknown_optional','availability','source_peak_positions','possible_beats',
    'shared_grid_compatible_beats','disjoint_native_grid_targets','universe_beats'}
_writers=WeakValueDictionary()


def db_path(path):return Path(path).with_suffix('.v3.sqlite')
def creation_path(path):return Path(path).with_suffix('.v3-owner.json')


def _creation(path):
    marker=creation_path(path)
    if not marker.is_file():return None
    try:row=json.loads(marker.read_bytes())
    except Exception as exc:raise JournalIntegrityError('Broken compact-journal ownership marker')from exc
    if row.get('version')!=3 or row.get('status')not in ('initializing','ready') or len(row.get('base_sha256',''))!=64:
        raise JournalIntegrityError('Unknown compact-journal ownership marker')
    return row


def _mark(path,base,status):
    marker=creation_path(path);temp=marker.with_suffix('.new')
    raw=encode(dict(version=3,status=status,base_sha256=sha(base)))
    with temp.open('xb')as f:f.write(raw);f.flush();os.fsync(f.fileno())
    os.replace(temp,marker)


def _compressed(raw):return zlib.compress(raw,1)


class ProofCodec:
    """Store exact serialized tree bodies, preserving logical order & alias isolation."""
    def __init__(self,store):
        self.store=store;self.known=set();self.cache=OrderedDict();self.cache_limit=512
        self.new={};self.hits=0;self.misses=0;self.logical_body_bytes=0;self.unique_body_bytes=0

    def pack(self,value,field=None):
        if isinstance(value,dict):
            if REF in value or LITERAL in value:
                result={LITERAL:[[key,self.pack(v,key)]for key,v in value.items()]}
            else:result={key:self.pack(v,key)for key,v in value.items()}
            candidate=field in BODY_FIELDS or len(value)>=12 or ('disposition'in value and ('evidence'in value or 'checks'in value))
        elif isinstance(value,(list,tuple)):
            result=[self.pack(v,field)for v in value];candidate=field in BODY_FIELDS and len(value)>=4
        else:return value
        if not candidate:return result
        raw=encode(result)
        if len(raw)<220:return result
        key=sha(raw);self.logical_body_bytes+=len(raw)
        if key in self.known or key in self.new:self.hits+=1
        else:self.new[key]=raw;self.misses+=1;self.unique_body_bytes+=len(raw)
        return {REF:key}

    def commit(self):
        self.known.update(self.new);self.new.clear()

    def abort(self):self.new.clear()

    def _body(self,key):
        if not isinstance(key,str)or len(key)!=64:raise JournalIntegrityError('Malformed content-addressed proof reference')
        if key in self.cache:
            self.cache.move_to_end(key);return self.cache[key]
        row=self.store.conn.execute('SELECT body, raw_bytes FROM proof WHERE hash=?',(key,)).fetchone()
        if row is None:raise JournalIntegrityError('Missing proof body; no musical refusal')
        try:raw=zlib.decompress(row[0]);body=json.loads(raw)
        except Exception as exc:raise JournalIntegrityError('Corrupt stored proof body')from exc
        if len(raw)!=row[1]or sha(raw)!=key:raise JournalIntegrityError('Content-addressed proof checksum mismatch')
        self.known.add(key);self.cache[key]=body
        while len(self.cache)>self.cache_limit:self.cache.popitem(last=False)
        return body

    def unpack(self,value,ancestors=None):
        ancestors=set()if ancestors is None else ancestors
        if isinstance(value,dict):
            if REF in value:
                if len(value)!=1:raise JournalIntegrityError('Malformed proof marker')
                k=value[REF]
                if k in ancestors:raise JournalIntegrityError('Cyclic stored proof body')
                ancestors.add(k)
                try:return self.unpack(self._body(k),ancestors)
                finally:ancestors.remove(k)
            if LITERAL in value:
                if len(value)!=1:raise JournalIntegrityError('Malformed literal marker')
                return {k:self.unpack(v,ancestors)for k,v in value[LITERAL]}
            return {k:self.unpack(v,ancestors)for k,v in value.items()}
        if isinstance(value,list):return [self.unpack(v,ancestors)for v in value]
        return value


class Store:
    """Database holds both transaction chain and proof bodies in one commit.

    In-memory mode is only for read-only historical benchmarks. Runtime uses
    native SQLite rollback journal and synchronous FULL. No partial prefix of
    a failed write is ever visible. A stale sender cannot append to a new head.
    """
    def __init__(self,conn):self.conn=conn;self.codec=ProofCodec(self)

    @classmethod
    def create(cls,conn,base):
        self=cls(conn)
        c=conn
        c.execute('BEGIN IMMEDIATE')
        try:
            c.execute('CREATE TABLE meta (id INTEGER PRIMARY KEY CHECK(id=1), version INTEGER NOT NULL, base_hash TEXT NOT NULL, sequence INTEGER NOT NULL, head TEXT NOT NULL)')
            c.execute('CREATE TABLE proof (hash TEXT PRIMARY KEY, body BLOB NOT NULL, raw_bytes INTEGER NOT NULL) WITHOUT ROWID')
            c.execute('CREATE TABLE tx (sequence INTEGER PRIMARY KEY, head TEXT NOT NULL, payload BLOB NOT NULL, source_rows INTEGER NOT NULL)')
            c.execute('INSERT INTO meta VALUES (1,3,?,0,?)',(sha(base),sha(base)))
            c.execute('COMMIT')
        except BaseException:
            c.execute('ROLLBACK');raise
        return self

    @classmethod
    def memory(cls,base):return cls.create(sqlite3.connect(':memory:',isolation_level=None),base)

    @classmethod
    def disk(cls,path,base,*,create=False,readonly=False):
        path=Path(path)
        if readonly:conn=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True,isolation_level=None,timeout=0)
        else:
            conn=sqlite3.connect(path,isolation_level=None,timeout=0)
            conn.execute('PRAGMA journal_mode=DELETE');conn.execute('PRAGMA synchronous=FULL')
        try:
            if create:return cls.create(conn,base)
            self=cls(conn);self.head(base);return self
        except BaseException:conn.close();raise

    def head(self,base=None):
        row=self.conn.execute('SELECT version,base_hash,sequence,head FROM meta WHERE id=1').fetchone()
        if not row or row[0]!=3 or(base is not None and row[1]!=sha(base)):
            raise JournalIntegrityError('New journal base identity mismatch')
        return row[2],row[3]

    def append(self,deltas,*,sequence,previous,failpoint=None):
        if not isinstance(deltas,(list,tuple))or not deltas:raise JournalIntegrityError('Empty transaction')
        codec=self.codec;c=self.conn
        try:
            packed=[codec.pack(d)for d in deltas]
            raw=encode(dict(sequence=sequence+1,previous=previous,deltas=packed));head=sha(raw)
            c.execute('BEGIN IMMEDIATE')
            if self.head()!=(sequence,previous):raise JournalIntegrityError('External/concurrent head changed; do not retry an acoustic slot')
            for key,body in codec.new.items():
                try:c.execute('INSERT INTO proof VALUES(?,?,?)',(key,_compressed(body),len(body)))
                except sqlite3.IntegrityError:
                    # A second caller's exact body is allowed only after
                    # comparing its full verified bytes, never by name alone.
                    old=c.execute('SELECT body,raw_bytes FROM proof WHERE hash=?',(key,)).fetchone()
                    if not old or old[1]!=len(body)or zlib.decompress(old[0])!=body:raise JournalIntegrityError('Proof body identity collision/corruption')
            if failpoint:failpoint('after_proofs')
            c.execute('INSERT INTO tx VALUES(?,?,?,?)',(sequence+1,head,_compressed(raw),len(deltas)))
            c.execute('UPDATE meta SET sequence=?,head=? WHERE id=1',(sequence+1,head))
            if failpoint:failpoint('before_commit')
            c.execute('COMMIT')
        except BaseException:
            if c.in_transaction:c.execute('ROLLBACK')
            codec.abort();raise
        codec.commit()
        return sequence+1,head

    def replay(self,base):
        expected=self.head(base);state=json.loads(base);sequence=0;previous=sha(base);source_rows=0
        # A fresh read always validates the entire committed chain and all
        # referenced proof identities, not an unverified table snapshot.
        codec=ProofCodec(self)
        for seq,head,compressed,count in self.conn.execute('SELECT sequence,head,payload,source_rows FROM tx ORDER BY sequence'):
            try:raw=zlib.decompress(compressed);obj=json.loads(raw)
            except Exception as exc:raise JournalIntegrityError('Corrupt committed transaction payload')from exc
            if seq!=sequence+1 or obj.get('sequence')!=seq or obj.get('previous')!=previous or sha(raw)!=head or len(obj.get('deltas',[]))!=count:
                raise JournalIntegrityError('Committed transaction chain mismatch')
            for packed in obj['deltas']:legacy._apply(state,codec.unpack(packed));source_rows+=1
            sequence=seq;previous=head
        if (sequence,previous)!=expected:raise JournalIntegrityError('Journal head changed or is incomplete')
        # Retain hashes of verified referenced bodies only, not the proof PCM
        # or any hidden proof map. New writes can intern these without re-I/O.
        self.codec.known.update(codec.known)
        return state,previous,sequence,source_rows

    def stats(self):
        rows=self.conn.execute('SELECT count(*),coalesce(sum(length(body)),0),coalesce(sum(raw_bytes),0) FROM proof').fetchone()
        tx=self.conn.execute('SELECT count(*),coalesce(sum(length(payload)),0),coalesce(sum(source_rows),0) FROM tx').fetchone()
        return {'proof_objects':rows[0],'proof_compressed_bytes':rows[1],'proof_unique_raw_bytes':rows[2],
            'transactions':tx[0],'transaction_compressed_bytes':tx[1],'source_delta_rows':tx[2],
            'database_bytes':self.conn.execute('PRAGMA page_count').fetchone()[0]*self.conn.execute('PRAGMA page_size').fetchone()[0],
            'proof_references_reused':self.codec.hits,'proof_references_created':self.codec.misses,'proof_logical_body_bytes':self.codec.logical_body_bytes}

    def close(self):self.conn.close()


def read_chain(path):
    path=Path(path);db=db_path(path)
    if not db.exists():
        marker=_creation(path)
        if marker is not None and marker['status']=='ready':raise JournalIntegrityError('Ready compact journal transaction store disappeared')
        return legacy.read_chain(path)
    if legacy.wal_path(path).exists():raise JournalIntegrityError('Mixed old/new journal histories; explicit repair required')
    base=path.read_bytes();store=Store.disk(db,base,readonly=True)
    try:state,previous,sequence,_=store.replay(base);return state,previous,sequence
    finally:store.close()


def read_state(path):return read_chain(path)[0]
def snapshot_bytes(path):return encode(read_state(path))


def read_fields(path,*fields):
    path=Path(path);writer=_writers.get(str(path.resolve()))
    if writer is not None and not writer.failed and not any(k in HISTORY for k in fields) and writer.file_witness==(legacy._stat(path),legacy._stat(writer.wal)):
        if writer.store.head()!=(writer.sequence,writer.prior):raise JournalIntegrityError('Journal head changed externally')
        data={**writer.scalars,**writer.maps};return {k:deepcopy(data[k])for k in fields if k in data}
    data=read_state(path);return {k:data[k]for k in fields if k in data}


class DeltaJournal(legacy.DeltaJournal):
    """Same state/save API, new committed store. Old ledgers are read-only."""
    def __init__(self,path,state=None):
        self.path=Path(path);self.wal=db_path(path);self.failed=False
        if legacy.wal_path(self.path).exists():raise JournalIntegrityError('Legacy ledger is not silently rewritten; use old renderer')
        if self.path.exists():
            if state is not None:raise JournalIntegrityError('Existing immutable base must be resumed')
            raw=self.path.read_bytes();marker=_creation(self.path)
            if not self.wal.exists():
                # Creation interruption before the first DB transaction: only
                # an explicitly V3-owned initializing base is recoverable.
                if marker is None or marker['status']!='initializing' or marker['base_sha256']!=sha(raw):
                    raise JournalIntegrityError('Existing non-V3 or missing ready store; no migration/reset')
                original=json.loads(raw)
                if original.get('steps') or original.get('events') or original.get('active') or original.get('accepted') or original.get('native_refusals'):
                    raise JournalIntegrityError('Nonempty base has no transaction store')
                self.store=Store.disk(self.wal,raw,create=True);self.state=original;self.prior=sha(raw);self.sequence=0
            else:
                self.store=Store.disk(self.wal,raw);self.state,self.prior,self.sequence,_=self.store.replay(raw)
            if marker is not None and marker['base_sha256']!=sha(raw):raise JournalIntegrityError('V3 ownership marker belongs to another base')
            if marker is None or marker['status']!='ready':_mark(self.path,raw,'ready')
        else:
            if state is None or self.wal.exists():raise JournalIntegrityError('No valid base')
            self.path.parent.mkdir(parents=True,exist_ok=True);raw=encode(state);temp=self.path.with_suffix('.initial')
            marker=_creation(self.path)
            if marker is not None and (marker['status']!='initializing' or marker['base_sha256']!=sha(raw)):
                raise JournalIntegrityError('Interrupted compact book ownership does not match the same initial binding')
            if marker is None:_mark(self.path,raw,'initializing')
            with temp.open('xb')as f:f.write(raw);f.flush();os.fsync(f.fileno())
            os.replace(temp,self.path)
            self.store=Store.disk(self.wal,raw,create=True);self.state=state;self.prior=sha(raw);self.sequence=0
            _mark(self.path,raw,'ready')
        self.histories={};self.positions={};self.maps={};self.scalars={};self._capture()
        self.file_witness=(legacy._stat(self.path),legacy._stat(self.wal));_writers[str(self.path.resolve())]=self

    def save(self):
        if self.failed:raise JournalIntegrityError('Previous write not reconciled')
        if _writers.get(str(self.path.resolve()))is not self or self.file_witness!=(legacy._stat(self.path),legacy._stat(self.wal)):
            raise JournalIntegrityError('Concurrent or external journal change')
        state=self.state;delta=dict(set={},remove=[],maps={},history={})
        for k in HISTORY:
            if k not in state:
                if k in self.histories:raise JournalIntegrityError('History removed')
                continue
            if k not in self.histories:
                state[k]=legacy.History(legacy.freeze(x)for x in state[k]);self.histories[k]=state[k]
            if state[k]is not self.histories[k]:raise JournalIntegrityError('History replaced')
            start=self.positions.get(k,0)
            if len(state[k])<start:raise JournalIntegrityError('History truncated')
            if k not in self.positions or len(state[k])!=start:delta['history'][k]=dict(start=start,append=state[k][start:])
        for k in MAPS:
            before=self.maps.get(k,{})
            if k not in state:
                if k in self.maps:delta['remove'].append(k)
                continue
            after=state[k];changes={i:v for i,v in after.items()if i not in before or before[i]!=v};removed=[i for i in before if i not in after]
            if changes or removed or k not in self.maps:delta['maps'][k]=dict(set=changes,remove=removed)
        for k,v in state.items():
            if k not in HISTORY+MAPS and(k not in self.scalars or self.scalars[k]!=v):delta['set'][k]=v
        delta['remove'].extend(k for k in self.scalars if k not in state)
        if not any(delta.values()):return
        try:self.sequence,self.prior=self.store.append([delta],sequence=self.sequence,previous=self.prior)
        except BaseException:self.failed=True;raise
        self._capture(delta);self.file_witness=(legacy._stat(self.path),legacy._stat(self.wal))

    def close(self):
        self.store.close()
        if _writers.get(str(self.path.resolve()))is self:del _writers[str(self.path.resolve())]


def ladder_adapter(original):
    class JournalLadder(original):
        def __init__(self,path,variants,pair,*,build_id):
            self.path=Path(path);self.variants=deepcopy(variants);self.pair=list(pair)
            assert variants and variants[-1]['method']=='native_switch'
            assert [v['rank']for v in variants]==list(range(1,len(variants)+1))
            # Use exactly the upstream binding digest, including all fields.
            owner=sys.modules[original.__module__];digest=owner.digest;error=owner.LadderProtocolError
            binding=dict(build_id=build_id,pair=self.pair,catalogue_sha256=digest(variants))
            initial=None if self.path.exists()else dict(schema=1,binding=binding,steps={},native_refusals={},accepted=None,active=None,service_blocked=None,events=[])
            self.journal=DeltaJournal(self.path,initial);self.state=self.journal.state
            if self.state['binding']!=binding:raise error('Cannot reset or transfer an existing ladder')
            self._batch_limit=0;self._pending=0;self._inside_skip=False;self._deferred_notes=[]

        def save(self):
            if self._batch_limit and self._inside_skip:
                self._pending+=1
                if self._pending>=self._batch_limit:self.flush_prechecks()
                return
            if self._pending:raise JournalIntegrityError('Non-precheck state mutation tried to cross uncommitted ordered batch')
            self.journal.save()

        def skip(self,*a,**kw):
            self._inside_skip=True
            try:return super().skip(*a,**kw)
            finally:self._inside_skip=False

        def flush_prechecks(self):
            if self._pending:
                self.journal.save();self._pending=0
            notes,self._deferred_notes=self._deferred_notes,[]
            for fn,args,kwargs in notes:fn(*args,**kwargs)

        def note_after_commit(self,fn,*args,**kwargs):
            if self._pending:self._deferred_notes.append((fn,args,kwargs))
            else:fn(*args,**kwargs)

        @contextmanager
        def batch_prechecks(self,limit=32):
            if self._batch_limit or self._pending or not 1<=limit<=128:raise JournalIntegrityError('Invalid/nested ordered batch')
            self._batch_limit=limit
            try:yield self
            finally:
                try:self.flush_prechecks()
                finally:self._batch_limit=0

        # A real producer/terminal/changed-context transition always observes
        # a fully committed prefix; never confuse durable preliminary skips
        # with an active one-attempt ticket.
        def begin(self,*a,**kw):self.flush_prechecks();return super().begin(*a,**kw)
        def finish(self,*a,**kw):self.flush_prechecks();return super().finish(*a,**kw)
        def service_failure(self,*a,**kw):self.flush_prechecks();return super().service_failure(*a,**kw)
        def reconcile_service(self,*a,**kw):self.flush_prechecks();return super().reconcile_service(*a,**kw)
        def recheck_zero_attempt_prechecks(self,*a,**kw):
            self.flush_prechecks();method=getattr(super(),'recheck_zero_attempt_prechecks',None)
            if method is None:raise JournalIntegrityError('Archived ladder protocol has no exact changed-context recheck authority; no automatic migration or reset')
            return method(*a,**kw)
        def supersede_accepted(self,*a,**kw):self.flush_prechecks();return super().supersede_accepted(*a,**kw)
        def terminal_permitted(self,*a,**kw):self.flush_prechecks();return super().terminal_permitted(*a,**kw)
    return JournalLadder


def transform_fresh_runtime(finite_source,projection_source):
    """Guarded source transforms for the observed frozen-engine boundaries.

    Copy module as `verdict_journal_v3.py`; install it as the fresh runtime's
    `journal` alias before ANY readers. This function only returns source;
    no files are touched. New engine must verify original pins before using it.
    """
    marker=' def _select(self,plan,rows,files,pair,folder,controls):'
    if finite_source.count(marker)!=1:raise ValueError('Selector contract changed')
    replacement=marker+'\n  with self._book(pair).batch_prechecks():\n   return self._select_core_v3(plan,rows,files,pair,folder,controls)\n def _select_core_v3(self,plan,rows,files,pair,folder,controls):'
    a=finite_source.replace(marker,replacement)
    s=a.index(' def _select_core_v3(');e=a.index(' def start_actual(',s);section=a[s:e]
    text="self.note('variant_precheck_skipped'"
    if section.count(text)!=5:raise ValueError('Unrecognized precheck telemetry boundary')
    section=section.replace(text,"book.note_after_commit(self.note,'variant_precheck_skipped'")
    marker2="   if node['method'].startswith(('loop_','pitch_'))or node['method']=='riff_support':"
    if section.count(marker2)!=1:raise ValueError('Source effect producer boundary changed')
    section=section.replace(marker2,marker2+'\n    book.flush_prechecks() # durable before any producer/side effect')
    text="self.note('variant_tool_prerequisite_refused'"
    if section.count(text)!=1:raise ValueError('Tool refusal boundary changed')
    section=section.replace(text,"book.note_after_commit(self.note,'variant_tool_prerequisite_refused'")
    a=a[:s]+section+a[e:]
    b=projection_source
    marker3='    if not old:return []\n    for key in old:del book.state[\'steps\'][key]'
    if b.count(marker3)!=1:raise ValueError('Service-only metadata repair boundary changed')
    b=b.replace(marker3,'    if not old:return []\n    book.flush_prechecks()\n    for key in old:del book.state[\'steps\'][key]')
    compile(a,'fresh-finite-search','exec');compile(b,'fresh-service-only','exec');return a,b


def install_as_journal_for_fresh_runtime():
    """Explicit fresh-bootstrap alias; all legacy imported readers use V3 API."""
    current=sys.modules[__name__];existing=sys.modules.get('journal')
    if existing is not None and existing not in (legacy,current):raise JournalIntegrityError('Another journal module is installed')
    # Refuse if any consumer already loaded the old class/reader functions.
    if any(n in sys.modules for n in ('finite_search','run_rebuild','sealed_input_archives','wavpack_archives')):
        raise JournalIntegrityError('Install compact journal before constructing the fresh runtime')
    sys.modules['journal']=current
