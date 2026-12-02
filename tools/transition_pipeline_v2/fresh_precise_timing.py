"""Fresh-build activation of exact sample timing, with isolated receipt identities.

This is intentionally not installed on an existing/later-resumed programme.
The caller must pin the new module files in its new build packet before
opening new native-clock/clip/overlap receipts. Existing native audio remains
immutable and is never relabelled as newly verified by this helper.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
import copy
import hashlib
import json

try:
    from .attack_timing_exact import isolated_trial_exact_timing, project_attack_events
except ImportError:  # copied isolated engine adds the pipeline path directly
    from attack_timing_exact import isolated_trial_exact_timing, project_attack_events


_TIMING_FILES=('attack_timing_exact.py','attack_sample_match.py','attack_anchor_varispeed.py',
               'fresh_precise_timing.py')
_RECEIPT_STAGES=('native_clock','clip','overlap')


def code_identity():
    folder=Path(__file__).resolve().parent
    files={name:hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in _TIMING_FILES}
    return hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest(),files


def _rekey(previous,code,stage):
    return hashlib.sha256(json.dumps({'previous':previous,'exact_timing_code':code,'stage':stage,
                                      'isolated_fallback':True},sort_keys=True).encode()).hexdigest()


@contextmanager
def activate_exact_timing(session, *, fresh_build, signal_memo=None, measurement_module=None):
    """Install BEFORE the run's SignalMemo and before creating receipt stores.

    The ordinary final verifiers and their thresholds are retained. Cache
    namespaces affected by the exact detector are versioned explicitly,
    because the stock stage fingerprint does not traverse external modules.
    Caller owns the newly admitted session and immutable packet, and must
    validate the original verifier pins before entering this context.
    """
    if fresh_build is not True:raise ValueError('Exact timing requires a fresh versioned build, not an existing ledger')
    if (signal_memo is None)!=(measurement_module is None):raise ValueError('Signal memo and its measurement module must be supplied together')
    objects=session.objects;original=dict(objects.engines);code,_=code_identity()
    if any(stage in original for stage in _RECEIPT_STAGES):
        raise ValueError('Exact timing must be activated before the first affected receipt lookup')
    try:
        for stage in _RECEIPT_STAGES:objects.engines[stage]=_rekey(objects.engine_for(stage),code,stage)
        with isolated_trial_exact_timing(exact_isolated_fallback=True):
            if signal_memo is None:yield code
            else:
                with signal_memo.installed(measurement_module):yield code
    finally:
        # Preserve unrelated caches created inside the scope; only restore the
        # explicitly changed engine IDs on exit.
        for stage in _RECEIPT_STAGES:
            if stage in original:objects.engines[stage]=original[stage]
            else:objects.engines.pop(stage,None)


class AttackProjectionMemo:
    """Small exact geometry cache, independent of effect name/gain envelopes."""
    def __init__(self,capacity=512):
        if type(capacity)is not int or not 1<=capacity<=4096:raise ValueError('Bounded index size required')
        self.capacity=capacity;self.rows=OrderedDict();self.hits=0;self.misses=0

    def get(self,warp,sample_rate,*,source_identity):
        if not source_identity:raise ValueError('Immutable prepared source identity required')
        data={'anchors':warp['anchors'],'trim_start_seconds':warp['trim_start_seconds'],
              'source_events':{role:row.get('events',[])for role,row in warp.get('source_kick_alignment',{}).items()},
              'identity':source_identity,'sample_rate':sample_rate}
        key=hashlib.sha256(json.dumps(data,sort_keys=True,allow_nan=False).encode()).hexdigest()
        if key in self.rows:
            self.hits+=1;self.rows.move_to_end(key)
        else:
            self.misses+=1;self.rows[key]=project_attack_events(warp,sample_rate)
            if len(self.rows)>self.capacity:self.rows.popitem(last=False)
        # A detector/backend of unknown physical displacement never turns
        # this mathematical evidence into a hard acoustic refusal.
        return copy.deepcopy(self.rows[key])
