"""Exact source-effect reuse and bounded hot-file planning.

Only byte identities verified by the original session and a witnessed
no-repair alignment may avoid materializing the original baseline. Existing
effect output restoration/hash checks and new producer admission are unchanged.
"""
from collections import OrderedDict, Counter
from copy import deepcopy
import hashlib
import inspect
import json
import os
from pathlib import Path

FIELDS=('path','vocal_path','drum_path')


def signature(kind,params,inputs,tools):
    # Exact old engine serialization, including insertion order.
    return hashlib.sha256(str(dict(kind=kind,parameters=params,inputs=inputs,tools=tools)).encode()).hexdigest()


def binding(prepared,hashes,align):
    value=[prepared,hashes,hashlib.sha256(inspect.getsource(align).encode()).hexdigest()]
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


class Effects:
    def __init__(self,limit=128):self.witnesses=OrderedDict();self.limit=limit;self.hits=0;self.misses=0

    def inputs(self,search,prepared,identity,kind,params,align,admission,ensure_baseline,sha):
        session=search.index.session
        # Original current digest verifies each exact logical input; it can
        # restore bytes if the installed storage identity cannot certify them.
        hashes={k:session.digest(prepared[k]) for k in FIELDS}
        key=binding(prepared,hashes,align);sig=signature(kind,params,hashes,search.tools)
        # A known no-repair input uses no alignment admission on the original
        # path. Do not memoize any previous gate for an actual repair.
        if key in self.witnesses and (sig in search.tool_cache or (search.root/'tool_cache'/('tool-'+sig+'.json')).is_file()):
            self.hits+=1;self.witnesses.move_to_end(key)
            return deepcopy(prepared),[],hashes
        self.misses+=1
        for field in FIELDS:ensure_baseline(prepared[field],session)
        p,edits=align(prepared,identity,getattr(search,'alignment_root',search.root),admission,search.lease)
        actual={k:sha(p[k]) for k in FIELDS}
        if not edits and p==prepared and actual==hashes:
            self.witnesses[key]=True
            while len(self.witnesses)>self.limit:self.witnesses.popitem(last=False)
        return p,edits,actual


def persist_tool(path,r,p,proof):
    """Preserve exactly the legacy receipt bytes, skip identical rewrites."""
    path=Path(path);content=json.dumps([r,p,proof],ensure_ascii=False,indent=2).encode('utf8')
    # Existing Windows text-mode receipts use native line endings.
    if os.linesep!='\n':content=content.replace(b'\n',os.linesep.encode())
    if path.is_file() and path.read_bytes()==content:return False
    path.parent.mkdir(exist_ok=True);tmp=path.with_suffix('.new')
    with tmp.open('wb') as f:f.write(content);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path);return True


class HotFiles:
    """Bounded advisory keep set for actual immediate consumers.

    Only paths witnessed by the caller; no audio arrays and no ownership or
    storage decision. The old storage admission and verification still run.
    """
    def __init__(self,limit=5):self.limit=limit;self.remaining=Counter();self.recent=OrderedDict()

    def plan(self,remaining):
        self.remaining=Counter(str(Path(p).resolve()) for p in remaining)
        self.recent=OrderedDict((p,None) for p in self.recent if self.remaining[p])

    def touched(self,path):
        p=str(Path(path).resolve())
        if self.remaining[p]:
            self.recent[p]=None;self.recent.move_to_end(p)
            while len(self.recent)>self.limit:self.recent.popitem(last=False)

    def consumed(self,path):
        p=str(Path(path).resolve())
        if self.remaining[p]>0:self.remaining[p]-=1
        if not self.remaining[p]:self.recent.pop(p,None)

    def keep(self):return set(self.recent)

    def clear(self):self.remaining.clear();self.recent.clear()


def restore_replay(paths,limit=5):
    """Upper-bound LRU opportunities from archive access sequence, not savings."""
    recent=OrderedDict();hits=0
    for item in paths:
        if item in recent:hits+=1;recent.move_to_end(item)
        else:
            recent[item]=None
            while len(recent)>limit:recent.popitem(last=False)
    return dict(accesses=len(paths),repeat_within_limit=hits,limit=limit)
