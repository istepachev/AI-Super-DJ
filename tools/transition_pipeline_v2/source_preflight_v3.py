"""Bounded, exact source-observation and timing preflight indexes.

No predicted transient position is a hard veto.  Only the same pinned
verifier's source observations, arithmetic necessities and immutable actual
render evidence are reusable.  An unmeasured prefix is UNKNOWN, not failure.
The optional adapter runs inside a separately admitted build; it never edits
the stock engine or persists PCM.
"""
from __future__ import annotations

from collections import Counter, OrderedDict, deque
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import inspect
import json
import math
from pathlib import Path
import threading
import time

import numpy as np
import soundfile as sf


VERSION='source-preflight-v3.1'
ENGINE_PINS={
    'attack_feasibility.py':'1add823b49d39b5aa3700a26de2e171196b5e8fe61415f407c6f01a14ba8a19b',
    'source_observability_fast.py':'0a3a21a7bfec6ea9192943c3656a142671e4706734047d394abd154db7814772',
    'pair_ceiling_memo.py':'70c27d545cd78ac6b88da4b66e1011acb069c26d7aaa1b366eb74aed8d5a9491',
    'exact_cue_precheck.py':'0d56f21ab89262a7b3133140ac891b2151185ffc94357d35b00574e77c09e18d',
    'source_context.py':'06192431744dc73e3902e8ae8beb3a3754216ffe9a4907ba9793eb386f0af4ec',
    'nominal_beat_prefix.py':'f9e99a342f13b915954dbd19208cc6471994d8a845db41e716080feebe779d13',
    'readonly_clock_cache.py':'97913f0808cf70148bc0fc48bf9bb9e1d3c3cd47b951b385972e9f74dea0a16f',
}
STOCK_PINS={
    'audit_warp_rates':'61f534dbc230d243db2822694ebedbe43fdb51dc8c67795e3fe4c9147fb9fe82',
    '_short_term_rate_span':'9b0f29e2cd4925d3d44ac554117ac2fd0ba0e8438e6e6d508e52528dbcd9e94f',
    '_fine_rate_views':'fc3f73d333f1b934fbff91af532bc59889c795f6ceea7797db20a0a7c86258fc',
    '_timing_limit_exceeded':'4f7871eee376116e7a078096e435a5f552fd04e4cb955a8bd5ba5488d569db8f',
    'required_bass_views':'2c90fdf0d6fe289124451bc6af1151c5b04a31cffa525a3796dc6110e5336c79',
    'transient_drift':'2e42071aecd20714d48e43d5b244d6a169ee7548c661b5319474add6cbb14569',
    'calibrate_window':'ea2d0314baa1c8ad771fafa2986a78749ac73e0c067abb2e0a8cdba295f7dd3f',
    'calibrate_render_windows':'32c81cb145e5ea825c1af2478a4f37deb39f1696d02a30122fadb9ce3a05f44b',
    'refine_with_native_clock_recovery':'e769741775ff9ec3a917c5784edf4bfe7322a7c28f6e759d09ed5558814269dd',
    'refine_source_controls':'6165dbc11053a971d507ff26ee4f68df78b01a6a653cdaa248e4289f7b7b64dd',
    'indexed_source_call':'7f487dfb3cf74ebbefea8777bc5a613683e50c82f9941da5e8137fa7e559daba',
    'bass_candidate_support':'314019fcd7ff0bbf1adc29e8c906d55b82218921e0fbd1cd5f682f2064aebe68',
}
METER_GUARD_PINS={
    'grid':'fbc8f889f20e356112e414add2ee9b8e3b7ec7389cf6eeb1a2ee6ebbe1557444',
    'invariant_geometry':'cd7e4f82686628745de2565358acb641f09dcfef4274e0e3fc16c5383ddc82cd',
    'incoming_evaluate':'27ee83a536d774d9085b64f9ab2cca0f1aaded90cfe9c644548b628260b6e5e4',
    'prefix_get':'8e7f45fc593ff21d4bd70ff7641abaf017536ad84270e1bd5ca2ca9a6c5e62f0',
}


def _encoded(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')


def _key(value):return hashlib.sha256(_encoded(value)).hexdigest()


def _sha_source(fn):return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()


def _digest_ok(x):return isinstance(x,str) and len(x)==64 and all(c in '0123456789abcdef' for c in x)


def unknown(reason):return {'state':'UNKNOWN','reason':reason,'hard_veto':False}


def verify_stock(attack=None):
    """The known stock pure numerical and actual-measurement gates are pinned."""
    from superdj import timing_safety as timing, integrity, source_observability, source_clock, sync
    functions=[timing.audit_warp_rates,timing._short_term_rate_span,timing._fine_rate_views,
               integrity._timing_limit_exceeded,source_observability.required_bass_views,
               source_clock.calibrate_window,source_clock.calibrate_render_windows,sync.transient_drift]
    if any(_sha_source(fn)!=STOCK_PINS[fn.__name__] for fn in functions):
        raise RuntimeError('Source preflight stock numerical contract changed')
    if attack is not None:attack.verify_contract()


def verify_engine(root, names):
    root=Path(root)
    for name in names:
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=ENGINE_PINS[name]:
            raise RuntimeError('Source preflight requires exact reviewed dependency: '+name)


def missing_native_meter(record):
    """Exactly the missing/zero metre resolution of pinned stock _grid.

    A valid accepted neural 4/4 decode is specifically NOT missing. This
    never infers a metre, modifies evidence, or rejects a musical candidate.
    Nonzero or unexpectedly malformed fields continue the original path.
    """
    try:
        details=record.get('grid')or{}
        meter=int(details.get('meter')or details.get('meter_declared')or record.get('meter')or 0)
        decoded=details.get('metrical_decode')or{}
        if not meter and decoded.get('accepted')is True and decoded.get('meter')==4:meter=4
    except (TypeError,ValueError,AttributeError,OverflowError):return False
    return meter==0


def meter_guard_hooks(engine_root,*,invariant=None,incoming=None,prefix=None,metrics):
    """Return scoped UNKNOWN-only wrappers; frozen render remains unmodified.

    A real archived meter=0 source could escape the source survey's UNKNOWN
    via its legacy fallback, divide beat_count by zero, and interrupt the
    controller. Only the optional proof functions with that missing datum
    are bypassed. Their original full render/grid admission stays in force.
    The invariants' PITCH_PROJECTION_PINS assignment may be adapted by the
    reviewed V3 effect transform; its actual geometry callable is pinned.
    """
    from superdj import render
    if _sha_source(render._grid)!=METER_GUARD_PINS['grid']:raise RuntimeError('Meter guard stock grid contract changed')
    root=Path(engine_root).resolve();hooks=[]
    for module in (invariant,incoming,prefix):
        if module is not None and not Path(module.__file__).resolve().is_relative_to(root):
            raise RuntimeError('Meter guard must target the isolated engine modules')
    if invariant is not None:
        original_geometry=invariant.geometry
        if _sha_source(original_geometry)!=METER_GUARD_PINS['invariant_geometry']:raise RuntimeError('Meter guard source survey contract changed')
        def guarded_geometry(plan,rows,pair,node,controls):
            r=next((x for x in rows if x.get('id')==pair[0]),None)
            if r is not None and missing_native_meter(r):
                metrics['missing_meter_invariant_unknown']+=1;return None
            return original_geometry(plan,rows,pair,node,controls)
        hooks.append((invariant,'geometry',original_geometry,guarded_geometry))
    if incoming is not None:
        original_evaluate=incoming.evaluate
        if _sha_source(original_evaluate)!=METER_GUARD_PINS['incoming_evaluate']:raise RuntimeError('Meter guard incoming ceiling contract changed')
        def guarded_evaluate(record,section,bars,controls):
            if missing_native_meter(record):metrics['missing_meter_incoming_unknown']+=1;return None
            return original_evaluate(record,section,bars,controls)
        hooks.append((incoming,'evaluate',original_evaluate,guarded_evaluate))
    if prefix is not None:
        original_get=prefix.BeatPrefixes.get
        if _sha_source(original_get)!=METER_GUARD_PINS['prefix_get']:raise RuntimeError('Meter guard nominal source-prefix contract changed')
        def guarded_get(self,record,limit):
            if missing_native_meter(record):metrics['missing_meter_prefix_unknown']+=1;return None
            return original_get(self,record,limit)
        # Do not wrap proof_for_exact_candidate itself: V3 verifies that
        # exact live entrypoint; it calls this class's lookup internally.
        hooks.append((prefix.BeatPrefixes,'get',original_get,guarded_get))
    return hooks


class BoundedMemo:
    """Small metadata-only LRU; no consumption of PCM or resource reservations."""
    def __init__(self,max_entries=512,max_bytes=2*1024**2):
        self.max_entries=max_entries;self.max_bytes=max_bytes;self.data=OrderedDict();self.bytes=0
        self.metrics=Counter();self.lock=threading.RLock()

    def get(self,k):
        with self.lock:
            if k not in self.data:self.metrics['miss']+=1;return None
            self.metrics['hit']+=1;self.data.move_to_end(k);return deepcopy(self.data[k][0])

    def put(self,k,value):
        size=len(_encoded(value))+len(str(k).encode('utf8'))+128
        if size>self.max_bytes:return
        with self.lock:
            if k in self.data:self.bytes-=self.data.pop(k)[1]
            while self.data and (self.bytes+size>self.max_bytes or len(self.data)>=self.max_entries):
                _,item=self.data.popitem(last=False);self.bytes-=item[1];self.metrics['evicted']+=1
            self.data[k]=(deepcopy(value),size);self.bytes+=size;self.metrics['stored']+=1


@dataclass(frozen=True)
class CoverageBits:
    """Exact set of metrical labels; no invented attack from a missing label."""
    universe: frozenset
    possible: frozenset
    complete: bool

    @classmethod
    def from_role(cls,r):
        if not r.get('complete'):return cls(frozenset(),frozenset(),False)
        universe=frozenset(r['universe_beats'])
        possible=frozenset(r.get('shared_grid_compatible_beats',r['possible_beats']))
        if (any(type(i)is not int or i<1 for i in universe|possible) or not possible<=universe):
            raise ValueError('Malformed source beat evidence')
        return cls(universe,possible,True)

    def minimum(self,count):
        if type(count)is not int or count<4:raise ValueError('Invalid shared beat count')
        total=len(self.universe);direct=min(8,count-1);coverage=max(8,math.ceil(.25*total)) if total>=32 else 0
        return direct,coverage,max(direct,coverage)

    def possible_prefix(self,verified,finalized):
        """Unfinished beats remain optimistically possible. Only exact final
        readback can mark a previously attempted event as finalized missing."""
        verified=frozenset(verified);finalized=frozenset(finalized)
        if not self.complete or not verified<=finalized<=self.universe or not verified<=self.possible:
            return None
        return verified | (self.possible-finalized)


def role_coverage_failures(ceiling,edges):
    """Equivalent numerical source-side gate to pinned required_role_checks."""
    failures=[]
    for role,edge in edges.items():
        if not edge or edge.get('tempo_technique')!='shared_phase_sync':continue
        count=edge['beats'];r=ceiling['roles'][role]
        if type(count)is not int or count<4:raise RuntimeError('Invalid shared beat count')
        if not r['complete']:continue
        bits=CoverageBits.from_role(r);direct,coverage,minimum=bits.minimum(count)
        eligible=r.get('shared_grid_compatible_beats',r['possible_beats'])
        # Stock inputs use sorted UNIQUE beat labels. Reject only with that
        # exact invariant; malformed metadata is not music.
        if len(eligible)!=len(bits.possible) or len(r['universe_beats'])!=len(bits.universe):
            raise ValueError('Duplicate source beat labels are not exact evidence')
        if len(bits.possible)<minimum:
            failures.append({'role':role,'available_upper_bound':len(bits.possible),'required_minimum':minimum,
                'paired_minimum':direct,'coverage_minimum':coverage,'universe_beats':len(bits.universe),
                'possible_beats':eligible,'disjoint_native_grid_targets':r.get('disjoint_native_grid_targets',[]),
                'edge':[edge['from'],edge['to']],
                'reason':'even perfect output recognition cannot pass the unchanged count/coverage gate'})
    return failures


def fixed_rate_prefix(warp,sample_rate,*,immutable_map=False,verified_contract=False):
    """Necessary stock rate witness from a prefix of one *fixed* exact map.

    The producer's recovery can choose another map, so this is not used to
    veto a coarse map before native-clock recovery.  Stock checks all base
    correction values and adds residual-cubic extrema; later samples cannot
    erase a violation already present in those base values.  A clear prefix
    says UNKNOWN, particularly when residual-cubic controls are present.
    """
    if not immutable_map:return unknown('native recovery or DSP can still choose another time map')
    if not verified_contract:verify_stock()
    try:
        a=warp['anchors'];ref=warp['timing_rate_reference'];n=len(a)
        if type(sample_rate)is not int or sample_rate<=0 or n<2 or n!=ref['anchor_count']:return unknown('incomplete immutable rate binding')
        if any(type(x.get(k))is not int for x in a for k in ('source_frame','output_frame')):return unknown('noninteger anchor')
        source=np.asarray([x['source_frame']for x in a],dtype=float);out=np.asarray([x['output_frame']for x in a],dtype=float)
        expected=np.asarray(ref['expected_musical_rates'],dtype=float);active=np.asarray(ref['monitored_intervals'],dtype=bool)
        ds=np.diff(source);dd=np.diff(out);limit=float(ref['maximum_timing_change']);window=float(ref.get('continuity_window_seconds',2.))
        if expected.shape!=(n-1,) or active.shape!=(n-1,) or not np.isfinite(np.r_[source,out,expected,limit,window]).all() or np.any(ds<=0) or np.any(dd<=0) or np.any(expected<=0) or limit<0 or window<=0:
            return unknown('invalid rate evidence belongs to stock integrity path')
        rates=ds/dd;ratios=rates/expected
    except (TypeError,KeyError,ValueError,OverflowError):return unknown('missing immutable rate evidence')
    # Keep stock float operations and exactly its original two tolerances.
    low=deque();high=deque();processed=0
    for i in np.flatnonzero(active):
        q=float(ratios[i]);change=abs(q-1)
        if change>limit+1e-5:
            return {'state':'REJECT','hard_veto':True,'criterion':'stock_rate_deviation','interval_index':int(i),
                'actual_relative_correction':change,'limit':limit,'processed_nodes':processed,
                'map_scope':'this immutable actual map only; no source ban or alternative-map veto'}
        for t in (float(out[i]/sample_rate),float(out[i+1]/sample_rate)):
            while low and low[0][0]<t-window:low.popleft()
            while high and high[0][0]<t-window:high.popleft()
            while low and low[-1][1]>=q:low.pop()
            while high and high[-1][1]<=q:high.pop()
            low.append((t,q));high.append((t,q));processed+=1
            span=high[0][1]-low[0][1]
            if span>.05+1e-5:
                return {'state':'REJECT','hard_veto':True,'criterion':'stock_bar_rate_span','interval_index':int(i),
                    'actual_correction_span':span,'limit':.05,'window_seconds':window,
                    'witness_output_seconds':sorted([low[0][0],high[0][0]]),'processed_nodes':processed,
                    'map_scope':'this immutable actual map only; no source ban or alternative-map veto'}
    return {**unknown('no base-rate contradiction; residual cubic/full stock audit still required'),
            'processed_nodes':processed}


def final_observation_prefix(clips,edge,*,finalized,possible,PCM_context,verified_contract=False):
    """Conservative early refusal of the current immutable actual overlap.

    `finalized[i]` labels whose full-context stock audit is definitively
    complete; `possible[i]` is an optimistic superset of every beat label
    the final gate could still see.  PCM_context is independent evidence from
    caller that exactly those finalized observations were read from the same
    *complete* immutable PCM and detector context.  No cropped/time-stretch
    preview can supply this authority.  A later rerender is a different
    candidate. At current backend this is an opt-in arithmetic criterion,
    not an incremental Rubber Band renderer.
    """
    if not isinstance(PCM_context,dict) or PCM_context.get('identical_complete_detector_context') is not True or PCM_context.get('final_pcm_unchanged') is not True or not _digest_ok(PCM_context.get('evidence_sha256')):
        return unknown('actual full-context finalized observations required; cropped/block DSP is not equivalent')
    if edge.get('tempo_technique')!='shared_phase_sync':return unknown('nonshared clock uses its own gate')
    if not verified_contract:verify_stock()
    from superdj.integrity import _timing_limit_exceeded
    from superdj.source_observability import required_bass_views
    try:
        count=edge['beats'];upper=float(PCM_context['maximum_possible_timestamp_seconds'])
        if type(count)is not int or count<4 or not math.isfinite(upper) or upper<1 or len(clips)!=2 or len(finalized)!=2 or len(possible)!=2:return unknown('incomplete final clock evidence')
        sides=[];future=[];totals=[];observed_max=[]
        for i,(clip,role) in enumerate(zip(clips,('tail','head'))):
            before=set(finalized[i]);may=set(possible[i]);w=clip.get('warp') or {};audit=(w.get('post_render_transient_audit')or {}).get('final') or {};src=(w.get('source_kick_alignment')or {}).get(role,{})
            if any(type(b)is not int or b<1 for b in before|may):return unknown('invalid beat labels')
            all_known=[p for p in audit.get('measured',[]) if p.get('role')==role]
            if not {p['beat']for p in all_known}<=may:return unknown('possible label universe omits actual observations')
            observed=[p for p in all_known if p['beat'] in before]
            present={p['beat']for p in observed}
            if not present<=may:return unknown('possible label universe omits actual observations')
            required=required_bass_views(src);requirements={'bass_body':set(required['mixture']), 'estimated_bass':set(required['estimate']),
                'initial_front':set(src.get('native_mixture_reference',{}).get('initial_front_required_beats',[]))}
            points={}
            for view,wanted in requirements.items():
                absent=(wanted&before)-{p['beat']for p in observed if p.get('view')==view}
                if absent:return {'state':'REJECT','hard_veto':True,'criterion':'finalized_mandatory_view_missing','side':i,'role':role,'view':view,'beats':sorted(absent)}
            for p in observed:
                actual=float(p['observed_seconds']);target=float(p['grid_output_seconds'])
                if max(abs(actual),abs(target))>upper or not math.isfinite(actual) or not math.isfinite(target):return unknown('timestamp bound not conservative')
                error=actual-target;points.setdefault(p['beat'],[]).append(error)
                if _timing_limit_exceeded(abs(error),.003,reference_seconds=upper):
                    return {'state':'REJECT','hard_veto':True,'criterion':'finalized_individual_clock_error','side':i,'role':role,'beat':p['beat'],'actual_error_seconds':error,'limit_seconds':.003}
            # Future observations cannot remove a finalized observed view or
            # establish a finalized missing beat; count sets optimistically.
            future.append(present|(may-before));sides.append(points)
            observed_max.append(max((abs(x) for values in points.values() for x in values),default=0.))
            # The known labels from the completed prefix are a lower bound
            # on stock reliability's denominator. More observations can only
            # increase it, never make the existing labels disappear.
            finalized_unknown={p['beat']for p in audit.get('unverified',[]) if p.get('role')==role and p['beat'] in before}
            totals.append(len(present|finalized_unknown))
        for beat in sides[0].keys()&sides[1].keys():
            error=max(abs(a-b)for a in sides[0][beat]for b in sides[1][beat])
            if _timing_limit_exceeded(error,.003,reference_seconds=upper):
                return {'state':'REJECT','hard_veto':True,'criterion':'finalized_paired_clock_error','beat':beat,'actual_error_seconds':error,'limit_seconds':.003}
        common=future[0]&future[1]
        if len(common)<min(8,count-1) and (not common or min(map(len,future))<8):
            return {'state':'REJECT','hard_veto':True,'criterion':'optimistic_future_paired_coverage','possible_common':len(common),'possible_sides':list(map(len,future))}
        if len(common)<min(8,count-1) and any(_timing_limit_exceeded(x,.0015,reference_seconds=upper) for x in observed_max):
            return {'state':'REJECT','hard_veto':True,'criterion':'unavoidable_sparse_clock_tolerance','possible_common':len(common),'maximum_finalized_error_seconds':max(observed_max),'limit_seconds':.0015}
        for side,total in enumerate(totals):
            minimum=max(8,math.ceil(.25*total)) if total>=32 else 0
            if len(future[side])<minimum:
                return {'state':'REJECT','hard_veto':True,'criterion':'optimistic_future_whole_window_coverage','side':side,'known_label_lower_bound':total,'coverage_minimum':minimum,'possible_beats':len(future[side])}
    except (TypeError,ValueError,KeyError,OverflowError):return unknown('invalid/missing full audit evidence; stock path required')
    return unknown('no immutable prefix contradiction, continue and run all stock checks')


def isolated_role_projection(mapping,trim,rate,peak_for_frame):
    """Exact stock fallback projection, consuming only measured peak facts.

    The peak observation depends on rounded sample coordinate and actual
    *clip* content.  The rate/offset uses the current original unrounded
    centre, so a changed tempo cannot incorrectly reuse a stale prediction.
    """
    points=mapping[1:-1];universe=list(range(1,len(points)+1));possible=[];positions=[];compatible=[];incompatible=[]
    for i,point in enumerate(points,1):
        centre=point['source_seconds']-trim;actual,good=peak_for_frame(round(centre*rate),centre)
        if good:possible.append(i)
        local_rate=(mapping[i+1]['source_seconds']-mapping[i-1]['source_seconds'])/(mapping[i+1]['output_seconds']-mapping[i-1]['output_seconds'])
        if not math.isfinite(local_rate)or local_rate<=0:raise RuntimeError('Invalid fallback local tempo')
        offset=(actual-centre)/local_rate
        slack=32*np.finfo(float).eps*max(1.,abs(point['output_seconds']),abs(point['output_seconds']+offset))
        feasible=abs(offset)<=.006+slack
        if good:(compatible if feasible else incompatible).append(i)
        positions.append({'beat':i,'source_seconds':actual+trim,'source_isolated':good,
            'mapped_source_offset_seconds':offset,'native_expected_output_seconds':point['output_seconds']+offset,
            'shared_grid_output_seconds':point['output_seconds'],'native_and_grid_targets_intersect':feasible})
    return {'possible_beats':possible,'universe_beats':universe,'observations':len(points),'complete':True,
            'source_peak_positions':positions,'shared_grid_compatible_beats':compatible,'disjoint_native_grid_targets':incompatible}


class SourcePreflightIndex:
    """Exact current source measurements and pure preflight results.

    `digest_for_path` MUST be the admitted session's content verifier. A path,
    filename, logical track ID or historic error alone is never a proof.
    The stock require() still runs its resource admission before output.
    """
    def __init__(self,stock,*,digest_for_path=None,metadata_bytes=4*1024**2):
        self.stock=stock;self.original_source=stock.source_ceiling;self.original_pair=stock.pair_ceiling
        self.original_role=stock.required_role_checks;self.digest_for_path=digest_for_path
        self.peak_memo=BoundedMemo(16384,metadata_bytes//2);self.pair_memo=BoundedMemo(256,metadata_bytes//4)
        self.role_memo=BoundedMemo(512,metadata_bytes//4);self.metrics=Counter()
        self.verified=False

    def enable(self,engine_root):
        verify_engine(engine_root,('attack_feasibility.py','source_observability_fast.py','pair_ceiling_memo.py'))
        verify_stock(self.stock);self.verified=True
        return self

    def source_ceiling(self,warp,rate,*,path=None):
        if not self.verified:return self.original_source(warp,rate,path=path)
        if any(s['events']for s in warp.get('source_kick_alignment',{}).values()) or path is None or self.digest_for_path is None:
            self.metrics['unchanged_source_branch']+=1
            return self.original_source(warp,rate,path=path)
        digest=self.digest_for_path(path)
        if not _digest_ok(digest):raise RuntimeError('Current admitted source PCM content identity is missing')
        report={'branch':'isolated_peaks','roles':{},'claim':'optimistic observation ceiling; no backend prediction is a hard veto'}
        peak=None
        with sf.SoundFile(path) as source:
            if source.samplerate!=rate:raise RuntimeError('Source rate changed before prediction')
            prefix=(VERSION,digest,rate,source.frames,source.channels,ENGINE_PINS['source_observability_fast.py'])
            def raw(frame,centre):
                nonlocal peak
                key=_key([*prefix,frame]);found=self.peak_memo.get(key)
                if found is not None:self.metrics['peak_hit']+=1;return float(found[0]),bool(found[1])
                if peak is None:peak=self.stock.peak_function(rate)
                began=time.perf_counter();value=peak(source,centre);self.metrics['peak_producer_seconds']+=time.perf_counter()-began
                self.metrics['peak_calls']+=1;self.peak_memo.put(key,[float(value[0]),bool(value[1])]);return value
            for role in ('head','tail'):
                report['roles'][role]=isolated_role_projection(warp['input_output_beat_mapping'][role],warp['trim_start_seconds'],rate,raw)
        if self.digest_for_path(path)!=digest:raise RuntimeError('Source PCM changed while verifying measured peaks')
        return report

    def required_role_checks(self,ceiling,edges):
        # A stock len/min check is cheaper than hashing even a compact proof.
        # Keep the original gate authoritative; CoverageBits is useful for
        # immutable prefix schedules, not as a slower whole-window cache.
        self.metrics['stock_role_gate_calls']+=1
        return self.original_role(ceiling,edges)

    @staticmethod
    def pair_binding(previous_clip,identity,warp,ceiling,edge):
        if not previous_clip or not edge or edge.get('tempo_technique')!='shared_phase_sync' or not ceiling['roles']['head']['complete']:return None
        if previous_clip['id']!=edge['from'] or identity!=edge['to']:return None
        ow=previous_clip.get('warp') or {};actual=(ow.get('post_render_transient_audit')or {}).get('final')or {};alignment=(ow.get('source_kick_alignment')or {}).get('tail',{})
        inc=(warp.get('source_kick_alignment')or {}).get('head',{});r=ceiling['roles']['head']
        if any(not isinstance(p,dict) or 'role'not in p for key in ('measured','unverified')for p in actual.get(key,[])):return None
        # Original optimistic_clip constructs only these point timestamps,
        # validates this source role, then the pinned pair/reliability gates
        # read the two named roles. Opposite role, source-path labels, mixer
        # controls and other programme tracks cannot affect these inputs.
        return [VERSION,'pair',previous_clip['id'],identity,
             {k:edge[k]for k in ('from','to','beats','tempo_technique')},
             {k:[p for p in actual.get(k,[]) if p.get('role')=='tail']for k in ('measured','unverified')},alignment,inc,
             [{k:p[k]for k in ('beat','output_seconds')}for p in warp['input_output_beat_mapping']['head'][1:-1]],
             {k:r[k]for k in ('complete','possible_beats','universe_beats','shared_grid_compatible_beats')if k in r}]

    def pair_ceiling(self,previous_clip,identity,warp,ceiling,edge):
        if not self.verified:return self.original_pair(previous_clip,identity,warp,ceiling,edge)
        try:b=self.pair_binding(previous_clip,identity,warp,ceiling,edge);key=_key(b)if b is not None else None
        except (KeyError,ValueError,TypeError):key=None
        if key is not None:
            cached=self.pair_memo.get(key)
            if cached is not None:return cached
        value=self.original_pair(previous_clip,identity,warp,ceiling,edge)
        # Keep negatives only; a candidate still follows actual verifier. No
        # positive result is adopted as a permission or bypass of stock gates.
        if key is not None and value.get('reject') is True:self.pair_memo.put(key,value)
        return value

    def report(self):
        out={**self.metrics,'peak_cache':dict(self.peak_memo.metrics),'role_cache':dict(self.role_memo.metrics),
                'pair_cache':dict(self.pair_memo.metrics),'approximate_serialized_metadata_bytes':self.peak_memo.bytes+self.role_memo.bytes+self.pair_memo.bytes}
        if hasattr(self,'clock'):
            out['native_clock_aliases']=dict(self.clock.metrics);out['approximate_serialized_metadata_bytes']+=self.clock.memo.bytes
        if hasattr(self,'controls'):
            out['source_controls']=dict(self.controls.metrics);out['approximate_serialized_metadata_bytes']+=self.controls.memo.bytes
        return out


class CueAdviceIndex:
    """Narrow exact prior-source refusal candidates before stock match().

    Runtime integration provides the current append-only advice list. This
    index is merely a lookup; the ORIGINAL match() must still recompute the
    current own-source binding and validate the original receipt.
    """
    def __init__(self,advice):
        self.rows=advice;self.table={};self.metrics=Counter();self.indexed=0;self.refresh(advice)

    def refresh(self,advice):
        # A stale index can only MISS a proof; stock match independently
        # rereads every candidate from the current list and checks the exact
        # source/CUE/receipt. The pinned planner uses append-only history or
        # replaces the complete list on resume, never edits old rows.
        if self.rows is not advice or self.indexed>len(advice):
            self.rows=advice;self.table.clear();self.indexed=0;self.metrics['rebuilt']+=1
        for i in range(self.indexed,len(advice)):
            a=advice[i]
            if not a.get('source_only_binding'):continue
            try:pair=tuple(a['pair']);role=a['failed_role'];identity=a['failed_source'];bars=a['bars'];cue=a['source_only_cue']
            except KeyError:continue
            if len(pair)!=2 or role not in ('head','tail') or identity!=pair[0 if role=='tail'else 1]:continue
            self.table.setdefault((pair,bars,role,identity,cue),[]).append(i)
        self.indexed=len(advice)

    def select(self,plan,pair,node):
        indices=[];bars=node['bars'];pair=tuple(pair)
        if not bars or node['method']=='native_switch':return []
        for role,identity,field in (('tail',pair[0],'end'),('head',pair[1],'start')):
            cue=plan['sections'][identity][field];indices.extend(self.table.get((pair,bars,role,identity,cue),()))
        self.metrics['queries']+=1;self.metrics['rows_considered']+=len(indices)
        return [self.rows[i] for i in sorted(indices)]


class ClockReceiptIndex:
    """Existing content-bound numeric native-clock results, no new PCM.

    A source filename is not a musical dependency of calibrate_window for an
    exact WAV byte identity. Keep source hash, extension, whole times/origin,
    band, front policy, same FFmpeg executable and stock engine fingerprint.
    Different local windows deliberately remain different. Historical output
    without its binding + verified receipt checksum cannot enter this index.
    """
    def __init__(self,*,max_bytes=2*1024**2):
        self.memo=BoundedMemo(2048,max_bytes);self.metrics=Counter()

    @staticmethod
    def canonical(binding):
        if set(binding)!={'dependencies','source_sha256','engine'}or not _digest_ok(binding['source_sha256']):return None
        d=binding['dependencies']
        if set(d)!={'path','times','origin','band','front_policy','ffmpeg'}or d['front_policy']!='coherent-earlier-front-v2':return None
        if Path(d['path']).suffix.lower()!='.wav':return None
        return _key([VERSION,'native-clock',binding['source_sha256'],binding['engine'],'.wav',
                     {k:v for k,v in d.items()if k!='path'}])

    def add_receipt(self,document,filename=None):
        if set(document)!={'binding','value','value_sha256'}or _key(document['value'])!=document['value_sha256']:
            raise RuntimeError('Native clock numeric receipt integrity mismatch')
        if filename is not None and Path(filename).stem!=_key(document['binding']):
            raise RuntimeError('Native clock filename/binding checksum mismatch')
        key=self.canonical(document['binding'])
        if key is None:self.metrics['unsupported']+=1;return
        found=self.memo.get(key)
        if found is not None:
            if found!=document['value']:raise RuntimeError('Identical native clock inputs have contradictory measured results')
            self.metrics['exact_alias']+=1;return
        self.memo.put(key,document['value']);self.metrics['unique_record']+=1

    def load(self,folder):
        for path in sorted(Path(folder).glob('*.json')):
            self.add_receipt(json.loads(path.read_text(encoding='utf8')),path)
        return self

    def get(self,binding):
        key=self.canonical(binding)
        if key is None:return None
        result=self.memo.get(key)
        self.metrics['alias_lookup_hit'if result is not None else'alias_lookup_miss']+=1
        return result


def replay_saved_isolated_role(role):
    """Independently verify the old exact disjoint-target/count proof from
    stored actual observations. This cannot rediscover the detector result or
    infer a missing native time-map/input fingerprint. Never used live to
    seed PCM cache entries when only an old report is available.
    """
    rows=role.get('source_peak_positions')
    if not isinstance(rows,list) or role.get('complete') is not True:return None
    possible=[];compatible=[];incompatible=[]
    for row in rows:
        beat=row['beat'];offset=row['mapped_source_offset_seconds'];target=row['shared_grid_output_seconds']
        slack=32*np.finfo(float).eps*max(1.,abs(target),abs(target+offset));feasible=abs(offset)<=.006+slack
        if feasible!=row['native_and_grid_targets_intersect'] or target+offset!=row['native_expected_output_seconds']:
            return None
        if row['source_isolated']:
            possible.append(beat);(compatible if feasible else incompatible).append(beat)
    return {'possible_beats':possible,'shared_grid_compatible_beats':compatible,'disjoint_native_grid_targets':incompatible,
            'universe_beats':list(range(1,len(rows)+1)),'observations':len(rows)}


class SourceControlsFailureMemo:
    """Exact source-control negative results, NOT a global track/CUE ban.

    The existing SDK caches successful source_controls, but a thrown
    SourceWindowFailure is only indexed at the broader clip stage. Record
    the EXACT input of the full native-recovery function and its structured
    final refusal. This avoids repeating a source assessment when only
    method/other programme metadata changed, after current source admission.
    Nothing is learned from error prose or incomplete historical reports.
    """
    def __init__(self,digest_for_path,engine_identity,*,max_bytes=1024**2):
        self.digest_for_path=digest_for_path;self.engine_identity=engine_identity
        self.memo=BoundedMemo(256,max_bytes);self.metrics=Counter()

    def binding(self,path,warp,sample_rate,evidence,enabled):
        # Input map can contain only numeric/metadata structures at this
        # exact stage. Any unhandled evidence field stays binding, not
        # stripped. Only actual opened WAV source paths are content aliases.
        if not isinstance(evidence,(dict,type(None))):return None
        if type(enabled)is not bool or type(sample_rate)is not int:return None
        clip_sha=self.digest_for_path(path)
        if not _digest_ok(clip_sha) or Path(path).suffix.lower()!='.wav':return None
        args=deepcopy(evidence)
        if args:
            for role,row in args.items():
                if not isinstance(row,dict):return None
                if row.get('path'):
                    p=row['path'];sha=self.digest_for_path(p)
                    if not _digest_ok(sha) or Path(p).suffix.lower()!='.wav':return None
                    row['path']={'exact_wav_sha256':sha}
        try:return [VERSION,'source-controls-failure',self.engine_identity,clip_sha,sample_rate,deepcopy(warp),args,enabled,
                    STOCK_PINS['refine_with_native_clock_recovery'],STOCK_PINS['refine_source_controls'],STOCK_PINS['bass_candidate_support']]
        except (ValueError,TypeError):return None

    @staticmethod
    def recognized(error):
        from superdj.timing_safety import SourceWindowFailure
        if not isinstance(error,SourceWindowFailure) or error.role not in (None,'head','tail'):return False
        ev=error.evidence or {}
        if ev.get('passed') is False:return True
        if type(ev.get('beat')) is not int or not isinstance(ev.get('source_seconds'),(int,float)):return False
        for field in ('native_mixture_reference','native_estimated_percussion_reference'):
            row=ev.get(field,{})
            d=row.get('delay_seconds');c=row.get('correlation')
            if row.get('recognized') is True and isinstance(d,(int,float)) and math.isfinite(d) and abs(d)>.003 and isinstance(c,(int,float)) and math.isfinite(c) and c>=.90:return True
        return False

    def call(self,original,stage,function,path,warp,sample_rate,*args,**options):
        if stage!='source_controls' or len(args)!=1 or set(options)-{'enabled'} or function.__name__!='refine_with_native_clock_recovery':
            return original(stage,function,path,warp,sample_rate,*args,**options)
        try:
            binding=self.binding(path,warp,sample_rate,args[0],options.get('enabled',False))
            key=_key(binding)if binding is not None else None
        except (ValueError,TypeError,OSError):key=None;binding=None
        if key is not None:
            stored=self.memo.get(key)
            if stored is not None:
                self.metrics['source_controls_refusal_hit']+=1
                from superdj.timing_safety import SourceWindowFailure
                # The frozen caller catches this error and stops the source
                # stage immediately; no template artifact or mutated warp
                # from a failed producer is an accepted output.
                raise SourceWindowFailure(stored['reason'],role=stored['role'],evidence=stored['evidence'])
        t=time.perf_counter()
        try:return original(stage,function,path,warp,sample_rate,*args,**options)
        except Exception as error:
            if key is not None and self.recognized(error):
                try:
                    # The failed producer may have mutated its live warp;
                    # verify its original source bytes are still identical.
                    after=self.binding(path,binding[5],sample_rate,args[0],options.get('enabled',False))
                    if _key(after)==key:
                        self.memo.put(key,{'reason':str(error),'role':error.role,'evidence':error.evidence})
                        self.metrics['source_controls_exact_refusal_observed']+=1
                except (ValueError,TypeError,OSError):pass
            raise
        finally:self.metrics['source_controls_stock_seconds']+=time.perf_counter()-t


@contextmanager
def installed(engine_root,attack,*,digest_for_path=None,exact_cue=None,clock_cache_module=None,clock_store=None,source_controls_engine=None,
              source_invariant_module=None,incoming_ceiling_module=None,nominal_prefix_module=None):
    """Reviewed isolated adapter. Invoke AFTER existing engine activation.

    The caller must supply the actual admitted session digest. No persistent
    source/audio state is created; all original resource/checkpoint gates sit
    outside these pure measurements and run unchanged.
    """
    index=SourcePreflightIndex(attack,digest_for_path=digest_for_path).enable(engine_root)
    meter_hooks=meter_guard_hooks(engine_root,invariant=source_invariant_module,incoming=incoming_ceiling_module,
                                 prefix=nominal_prefix_module,metrics=index.metrics)if any(x is not None for x in (source_invariant_module,incoming_ceiling_module,nominal_prefix_module))else[]
    # Verify optional seams before mutating ANY module globals.
    if exact_cue is not None:verify_engine(engine_root,('exact_cue_precheck.py','source_context.py'))
    if clock_cache_module is not None:
        if clock_store is None:raise ValueError('Numeric clock cache adapter requires the existing store')
        verify_engine(engine_root,('readonly_clock_cache.py',))
        index.clock=ClockReceiptIndex().load(clock_store.root)
        from native_store import plain
    source_controls_original=None
    if source_controls_engine is not None:
        if digest_for_path is None:raise ValueError('Source-controls proof requires current admitted PCM digest')
        from superdj import render_index, native_control_recovery, kick_grid, source_observability
        for fn in (render_index.indexed_source_call,native_control_recovery.refine_with_native_clock_recovery,kick_grid.refine_source_controls,source_observability.bass_candidate_support):
            if _sha_source(fn)!=STOCK_PINS[fn.__name__]:raise RuntimeError('Source-control recovery contract changed: '+fn.__name__)
        source_controls_original=render_index.indexed_source_call
        index.controls=SourceControlsFailureMemo(digest_for_path,source_controls_engine)
    originals=(attack.source_ceiling,attack.required_role_checks,attack.pair_ceiling)
    attack.source_ceiling=index.source_ceiling;attack.required_role_checks=index.required_role_checks;attack.pair_ceiling=index.pair_ceiling
    original_match=None
    if exact_cue is not None:
        original_match=exact_cue.match
        from types import SimpleNamespace
        def exact_match(search,plan,rows,files,pair,node,controls):
            if not hasattr(index,'advice'):
                index.advice=CueAdviceIndex(search.bad_nominal)
                index.metrics['cue_index_built']+=1
            else:index.advice.refresh(search.bad_nominal)
            before=index.advice.metrics['rows_considered'];subset=index.advice.select(plan,pair,node)
            index.metrics['cue_queries']+=1;index.metrics['cue_rows_considered']+=index.advice.metrics['rows_considered']-before
            if not subset:return None
            proxy=SimpleNamespace(bad_nominal=subset,root=search.root,index=search.index)
            return original_match(proxy,plan,rows,files,pair,node,controls)
        exact_cue.match=exact_match
    original_clock=None
    original_clock_produce=None
    if clock_cache_module is not None:
        original_clock=clock_cache_module.lookup
        original_clock_produce=clock_store.get_or_produce
        def clock_binding(store,deps):
            return dict(dependencies=plain(deps),source_sha256=store.session.digest(deps['path']),engine=store.session.objects.engine_for('native_clock'))
        def remember_clock(binding,value):
            index.clock.add_receipt(dict(binding=binding,value=plain(value),value_sha256=_key(plain(value))))
        def exact_clock_lookup(store,deps):
            if store is not clock_store:return original_clock(store,deps)
            # Direct receipt integrity checks remain untouched; only an
            # exact source/path alias on the old MISS uses our numeric index.
            original=original_clock(store,deps)
            if original is not clock_cache_module.MISS:return original
            binding=clock_binding(store,deps)
            result=index.clock.get(binding)
            return result if result is not None else original
        clock_cache_module.lookup=exact_clock_lookup
        def exact_clock_produce(deps,producer):
            # Normal producer path and its existing guarded receipt writer
            # stay authoritative. Add just the completed numeric metadata to
            # RAM, so later alias lookups need not rescan disk or reread PCM.
            before=clock_binding(clock_store,deps);value=original_clock_produce(deps,producer)
            if clock_binding(clock_store,deps)!=before:raise RuntimeError('Native clock source changed during producer')
            remember_clock(before,value);return value
        clock_store.get_or_produce=exact_clock_produce
    if source_controls_original is not None:
        def exact_controls(stage,function,path,warp,sample_rate,*args,**options):
            if function is not native_control_recovery.refine_with_native_clock_recovery:
                return source_controls_original(stage,function,path,warp,sample_rate,*args,**options)
            return index.controls.call(source_controls_original,stage,function,path,warp,sample_rate,*args,**options)
        render_index.indexed_source_call=exact_controls
    for mod,name,original,wrapper in meter_hooks:setattr(mod,name,wrapper)
    try:yield index
    finally:
        attack.source_ceiling,attack.required_role_checks,attack.pair_ceiling=originals
        if exact_cue is not None and original_match is not None:exact_cue.match=original_match
        if clock_cache_module is not None and original_clock is not None:clock_cache_module.lookup=original_clock
        if clock_store is not None and original_clock_produce is not None:clock_store.get_or_produce=original_clock_produce
        if source_controls_original is not None:render_index.indexed_source_call=source_controls_original
        for mod,name,original,wrapper in meter_hooks:setattr(mod,name,original)
