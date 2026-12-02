"""Bounded memo of *parsing*, not of authority or process state.

Every registry check still enumerates every file, reads its current bytes,
checks the per-file size bound, validates the owner/status, and calls the
original live OS observer for every named process. Entry identity is the hash
of the entire current document. Previously validated records are compressed
into their minimal inputs to this one pinned registry checker, rather than
retaining full commands, repeated owner objects and JSON documents in RAM.

This module intentionally cannot authorize a lease, omit an observation,
change an admission rule, or cache a result from observer.finished().
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
import hashlib
import inspect
import json
import sys
import threading
import time


READ_SHA = 'c545e87cc43eb9005b665ddfc43c00c208761208917faa4143a5feeb03dddbba'
CHECK_SHA = '40cbd94bdeab2dc97cff9798b1bae16b32f2402f698a9ffb29a7a54ac82f8208'
READER_LIMIT = 16 * 1024**2
# No more entries or byte budget than the old CheckedMetadataMemo. The cache
# stores only small tuples and digests, not audio or complete records.
MAX_ENTRIES = 16384
MAX_BYTES = 16 * 1024**2


def _function_sha(fn):
    return hashlib.sha256(inspect.getsource(inspect.unwrap(fn)).encode()).hexdigest()


class RegistryProjection:
    def __init__(self, *, max_entries=MAX_ENTRIES, max_bytes=MAX_BYTES):
        if not (0 <= max_entries <= MAX_ENTRIES and 0 <= max_bytes <= MAX_BYTES):
            raise ValueError('Projection may only reduce the existing metadata budget')
        self.max_entries, self.max_bytes = max_entries, max_bytes
        self.cache = OrderedDict()
        self.bytes = 0
        self.lock = threading.RLock()
        self.metrics = dict(registry_checks=0, documents_read=0, parsed=0,
                            hits=0, evictions=0, live_observations=0,
                            peak_projection_bytes=0, wall_seconds=0.)

    def _remember(self, key, value):
        # Conservative charged size includes an OrderedDict node and the key,
        # tuple and child values; shared strings are charged independently.
        charge = 256 + sys.getsizeof(key) + sys.getsizeof(value)
        for field in value:
            charge += sys.getsizeof(field)
            if isinstance(field, tuple):
                charge += sum(sys.getsizeof(x) for x in field)
        if not self.max_entries or charge > self.max_bytes:
            return
        with self.lock:
            old = self.cache.pop(key, None)
            if old is not None:
                self.bytes -= old[1]
            while self.cache and (len(self.cache) >= self.max_entries or self.bytes + charge > self.max_bytes):
                _, removed = self.cache.popitem(last=False)
                self.bytes -= removed[1]
                self.metrics['evictions'] += 1
            self.cache[key] = (value, charge)
            self.bytes += charge
            self.metrics['peak_projection_bytes'] = max(self.metrics['peak_projection_bytes'], self.bytes)

    def _read_projection(self, path, owner, owner_key, module):
        path = Path(path)
        if path.stat().st_size > READER_LIMIT:
            raise module.IntegrityError('Dispatch metadata exceeds its bounded reader')
        raw = path.read_bytes()
        self.metrics['documents_read'] += 1
        if len(raw) > READER_LIMIT:
            raise module.IntegrityError('Dispatch metadata exceeds its bounded reader')
        key = hashlib.sha256(raw).digest()
        with self.lock:
            hit = self.cache.get(key)
            if hit is not None and hit[0][0] == owner_key:
                self.cache.move_to_end(key)
                self.metrics['hits'] += 1
                child = hit[0][1]
                if child is None:
                    return None
                return dict(zip(('pid','birth_ticks','image'),child))
        self.metrics['parsed'] += 1
        # Same UTF-8/JSON/identity rules as the original read_checked. The
        # entire current raw document is still read and hashed on each hit.
        doc = json.loads(raw.decode('utf-8'))
        record = doc['payload']
        if module.key_for('dispatch_record',record) != doc['identity']:
            raise module.IntegrityError('Dispatch journal checksum mismatch')
        if record.get('owner') != owner:
            raise module.IntegrityError('Foreign dispatch record in an owned child registry')
        child = record.get('process')
        if child is None:
            if record['status'] not in ('not_started','returned','closed'):
                raise module.ServiceBlocked('Prior child launch remains unknown; no new heavy producer is admitted')
            self._remember(key, (owner_key,None))
        elif isinstance(child,dict) and set(child) == {'pid','birth_ticks','image'} and type(child['pid']) is int and type(child['birth_ticks']) is int and type(child['image']) is str:
            self._remember(key,(owner_key,(child['pid'],child['birth_ticks'],child['image'])))
        # Any unfamiliar child object is passed to the original observer
        # verbatim and never memoized; no partial schema interpretation.
        return child

    def check(self, root, owner, observer, module):
        began = time.perf_counter()
        self.metrics['registry_checks'] += 1
        try:
            root = Path(root)
            if not root.exists():
                return {'verified_finished':True,'named_dispatches':0,'unknown_launches':0}
            files = list(root.glob('*.json'))
            if len(files)>4096:
                raise module.IntegrityError('Owned dispatch registry exceeds its finite manifest bound')
            owner_key = bytes.fromhex(module.key_for('dispatch_owner_projection_v3',owner))
            for path in files:
                child = self._read_projection(path,owner,owner_key,module)
                if child is not None:
                    self.metrics['live_observations'] += 1
                    if not observer.finished(child):
                        raise module.ServiceBlocked('A named prior child process is still live or unknown; exclusive handoff is refused')
            return {'verified_finished':True,'named_dispatches':len(files),'unknown_launches':0}
        finally:
            self.metrics['wall_seconds'] += time.perf_counter()-began

    @contextmanager
    def installed(self, module):
        original = module.check_registry
        if _function_sha(original) != CHECK_SHA or _function_sha(module.read_checked) != READ_SHA:
            raise RuntimeError('Registry projection pin mismatch; use the unmodified original checker')
        def exact(root,owner,observer):
            return self.check(root,owner,observer,module)
        module.check_registry = exact
        try:
            yield self
        finally:
            if module.check_registry is not exact:
                raise RuntimeError('Registry checker scope changed unexpectedly')
            module.check_registry=original
            self.cache.clear()
            self.bytes=0
