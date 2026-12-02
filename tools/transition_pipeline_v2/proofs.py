"""Dependency-local exact cache, scoped to an unchanged numerical verifier.

No resource/ownership guard, path verification or acoustic post-check cached.
An unknown prediction cannot close a ladder rung.
"""
from collections import OrderedDict
from copy import deepcopy
import hashlib
import json


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


class LocalProofs:
    def __init__(self, version, limit=8192):
        self.version=version; self.limit=limit; self.data=OrderedDict(); self.hits=0; self.misses=0

    def get(self, kind, dependencies, compute):
        key=digest([self.version,kind,dependencies])
        if key in self.data:
            self.hits+=1; self.data.move_to_end(key)
            return deepcopy(self.data[key])
        result=compute()  # exceptions never become cached musical failures
        self.misses+=1; self.data[key]=deepcopy(result)
        while len(self.data)>self.limit: self.data.popitem(last=False)
        return result


def clock_wrapper(original, cache):
    """Original exact shared clock, reused across frequency/FX methods."""
    def shared_clock(a,b,beats,rate):
        return cache.get('shared-clock',[a,b,beats,rate],lambda:original(a,b,beats,rate))
    return shared_clock


def template_ceiling(original, cache):
    """Only the metadata branch of the pinned source ceiling.

    The fallback reads actual PCM; deliberately leave it unchanged. All
    downstream role/pair checks and admission remain on the original path.
    """
    def source_ceiling(warp,rate,*,path=None):
        sources=warp.get('source_kick_alignment',{})
        if not any(s['events'] for s in sources.values()):
            return original(warp,rate,path=path)
        # Original _beats deliberately rejects malformed types. Do not coerce.
        mapping=warp['input_output_beat_mapping']
        deps=[rate, {r:[p['beat'] for p in mapping[r][1:-1]] for r in ('head','tail')},
              {r:[e['beat'] for e in sources.get(r,{}).get('events',[])] for r in ('head','tail')}]
        # Original accepts numpy integral values and rejects bool/malformed
        # identities. Let original enforce its own validation in those cases.
        if any(type(b) is not int for group in deps[1:] for values in group.values() for b in values):
            return original(warp,rate,path=path)
        return cache.get('exact-template-ceiling',deps,lambda:original(warp,rate,path=path))
    return source_ceiling
