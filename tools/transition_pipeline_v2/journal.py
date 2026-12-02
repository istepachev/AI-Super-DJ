"""Durable delta journal for exclusive-owner, isolated ladder instances.

The original ladder remains the only authority for attempts/outcomes. This is
its persistence adapter. Legacy consumers must use read_state/snapshot_bytes;
an ordinary .json is the immutable base, never an up-to-date legacy view.
"""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
from weakref import WeakValueDictionary


def encode(value):
    return json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf8')


def sha(data): return hashlib.sha256(data).hexdigest()


class JournalIntegrityError(RuntimeError): pass


def _deny(*args,**kwargs): raise JournalIntegrityError('Historical event mutation is prohibited')


class FrozenDict(dict):
    __setitem__=__delitem__=clear=pop=popitem=setdefault=update=__ior__=_deny
    def __deepcopy__(self,memo): return {k:deepcopy(v,memo) for k,v in self.items()}


class FrozenList(list):
    __setitem__=__delitem__=clear=pop=remove=reverse=sort=append=extend=insert=__iadd__=__imul__=_deny
    def __deepcopy__(self,memo): return [deepcopy(v,memo) for v in self]


def freeze(value):
    if isinstance(value,dict):return FrozenDict({k:freeze(v) for k,v in value.items()})
    if isinstance(value,(list,tuple)):return FrozenList(freeze(v) for v in value)
    return value


class History(FrozenList):
    def append(self,value):list.append(self,freeze(value))
    def extend(self,values):
        for value in values:self.append(value)


HISTORY=('events','superseded_prechecks')
MAPS=('steps','native_refusals')
_writers=WeakValueDictionary()


def _stat(path):
    try:s=Path(path).stat();return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)
    except FileNotFoundError:return None


def _apply(state,delta):
    for k in delta['remove']:del state[k]
    for k,v in delta['set'].items():state[k]=v
    for k,edit in delta['maps'].items():
        target=state.setdefault(k,{})
        for p in edit['remove']:del target[p]
        target.update(edit['set'])
    for k,edit in delta['history'].items():
        target=state.setdefault(k,[])
        if len(target)!=edit['start']:raise JournalIntegrityError('History discontinuity')
        target.extend(edit['append'])


def wal_path(path):return Path(path).with_suffix('.wal')


def read_chain(path):
    path=Path(path);base=path.read_bytes();state=json.loads(base);prior=sha(base);sequence=0
    wal=wal_path(path)
    if wal.exists():
        with wal.open('rb') as stream:
            for line in stream:
                if not line.endswith(b'\n'):raise JournalIntegrityError('Incomplete journal tail: preserve original owner and recover explicitly')
                row=json.loads(line);payload=row['payload']
                if row['sha256']!=sha(encode(payload)) or payload['previous']!=prior or payload['sequence']!=sequence+1:
                    raise JournalIntegrityError('Journal chain mismatch; no musical refusal')
                _apply(state,payload['delta']);prior=row['sha256'];sequence+=1
    return state,prior,sequence


def read_state(path):return read_chain(path)[0]


def read_fields(path,*fields):
    """Read only committed live fields within the original exclusive owner.

    Reopen verifies/replays the full chain; never return unsaved mutations or
    cache a guard decision. Unexpected external modification forces reread.
    """
    path=Path(path);writer=_writers.get(str(path.resolve()))
    if writer is not None and not writer.failed and not any(k in HISTORY for k in fields) and writer.file_witness==(_stat(path),_stat(writer.wal)):
        data={**writer.scalars,**writer.maps}
        return {k:deepcopy(data[k]) for k in fields if k in data}
    data=read_state(path)
    return {k:data[k] for k in fields if k in data}


def snapshot_bytes(path):return encode(read_state(path))


class DeltaJournal:
    def __init__(self,path,state=None):
        self.path=Path(path);self.wal=wal_path(path);self.failed=False
        if self.path.exists():
            if state is not None:raise JournalIntegrityError('Existing immutable ledger must be resumed')
            self.state,self.prior,self.sequence=read_chain(self.path)
        else:
            if state is None or self.wal.exists():raise JournalIntegrityError('No valid base')
            self.state=state
            self.path.parent.mkdir(parents=True,exist_ok=True)
            raw=encode(state);temp=self.path.with_suffix('.initial')
            with temp.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
            os.replace(temp,self.path);self.prior=sha(raw);self.sequence=0
        self.histories={};self.positions={}
        self.maps={};self.scalars={}
        self._capture()
        self.file_witness=(_stat(self.path),_stat(self.wal));_writers[str(self.path.resolve())]=self

    def _capture(self,delta=None):
        for k in HISTORY:
            if k not in self.state:continue
            value=self.state[k]
            if k not in self.histories:
                value=History(freeze(x) for x in value);self.state[k]=value;self.histories[k]=value
            elif value is not self.histories[k]:raise JournalIntegrityError('History replaced')
            self.positions[k]=len(value)
        if delta is None:
            self.maps={k:deepcopy(self.state[k]) for k in MAPS if k in self.state}
            self.scalars={k:deepcopy(v) for k,v in self.state.items() if k not in HISTORY+MAPS}
        else:
            for k in delta['remove']:
                self.maps.pop(k,None);self.scalars.pop(k,None)
            for k,change in delta['maps'].items():
                prior=self.maps.setdefault(k,{})
                for item in change['remove']:del prior[item]
                prior.update(deepcopy(change['set']))
            self.scalars.update(deepcopy(delta['set']))

    def save(self):
        if self.failed:raise JournalIntegrityError('Previous write not reconciled')
        if _writers.get(str(self.path.resolve())) is not self or self.file_witness!=(_stat(self.path),_stat(self.wal)):
            raise JournalIntegrityError('Concurrent or external journal change; reconcile exact owner and committed history')
        state=self.state;delta=dict(set={},remove=[],maps={},history={})
        for k in HISTORY:
            if k not in state:
                if k in self.histories:raise JournalIntegrityError('History removed')
                continue
            if k not in self.histories:
                state[k]=History(freeze(x) for x in state[k]);self.histories[k]=state[k]
            if state[k] is not self.histories[k]:raise JournalIntegrityError('History replaced')
            start=self.positions.get(k,0)
            if len(state[k])<start:raise JournalIntegrityError('History truncated')
            if k not in self.positions or len(state[k])!=start:delta['history'][k]=dict(start=start,append=state[k][start:])
        for k in MAPS:
            before=self.maps.get(k,{})
            if k not in state:
                if k in self.maps:delta['remove'].append(k)
                continue
            after=state[k];changes={i:v for i,v in after.items() if i not in before or before[i]!=v}
            removed=[i for i in before if i not in after]
            if changes or removed or k not in self.maps:delta['maps'][k]=dict(set=changes,remove=removed)
        for k,v in state.items():
            if k not in HISTORY+MAPS and (k not in self.scalars or self.scalars[k]!=v):delta['set'][k]=v
        delta['remove'].extend(k for k in self.scalars if k not in state)
        if not any(delta.values()):return
        payload=dict(sequence=self.sequence+1,previous=self.prior,delta=delta);checksum=sha(encode(payload))
        row=encode(dict(payload=payload,sha256=checksum))+b'\n'
        try:
            with self.wal.open('ab') as f:f.write(row);f.flush();os.fsync(f.fileno())
        except BaseException:
            self.failed=True;raise
        self.sequence+=1;self.prior=checksum;self._capture(delta)
        self.file_witness=(_stat(self.path),_stat(self.wal))


def ladder_adapter(original):
    """Original protocol class, with identical state and durable delta saves."""
    class JournalLadder(original):
        def __init__(self,path,variants,pair,*,build_id):
            # Original constructor validates catalogue ordering and binding.
            # Recreate that validation on existing path from the replayed state.
            self.path=Path(path);self.variants=deepcopy(variants);self.pair=list(pair)
            assert variants and variants[-1]['method']=='native_switch'
            assert [x['rank'] for x in variants]==list(range(1,len(variants)+1))
            from strict_ladder import digest,LadderProtocolError
            binding=dict(build_id=build_id,pair=self.pair,catalogue_sha256=digest(variants))
            initial=None if self.path.exists() else dict(schema=1,binding=binding,steps={},native_refusals={},accepted=None,active=None,service_blocked=None,events=[])
            self.journal=DeltaJournal(self.path,initial);self.state=self.journal.state
            if self.state['binding']!=binding:raise LadderProtocolError('Cannot reset or transfer an existing ladder')
        def save(self):self.journal.save()
    return JournalLadder
