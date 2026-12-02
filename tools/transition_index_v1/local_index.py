"""Build-private numerical indexes. No audio, model, OS authority or quality cache.

The original window and warp functions are the producers. A geometry PASS means
only that that original geometry check passed. All audio checks still run.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import OrderedDict, Counter
from copy import deepcopy
from dataclasses import dataclass, asdict, is_dataclass
from pathlib import Path
import hashlib
import inspect
import json
import math
import os
import time
import numpy as np

VERSION = 'local-transition-index-v1'
WINDOW_FIELDS = ('id','bpm','duration','duration_seconds','beats','downbeats','grid',
                 'grid_status','grid_confidence','meter','cue_candidates','projected_loop')

def plain(value):
    if is_dataclass(value): return plain(asdict(value))
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, dict): return {str(k):plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [plain(v) for v in value]
    return value

def encode(value):
    return json.dumps(plain(value),sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf8')

def digest(value): return hashlib.sha256(encode(value)).hexdigest()

def file_sha(path):
    with Path(path).open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()

def source_sha(record):
    h=record.get('provenance',{}).get('source_sha256')
    if not isinstance(h,str) or len(h)!=64 or any(c not in '0123456789abcdef' for c in h):
        raise ValueError('Source index needs a content SHA-256')
    return h

def source_view(record):
    # These are every field read by the original locked-window producer and its
    # helpers, including all cue scoring inputs. No other track or mix recipe.
    return {k:deepcopy(record[k]) for k in WINDOW_FIELDS if k in record}

def engine_version(*modules):
    return digest(dict(schema=VERSION,implementation=file_sha(__file__),
        numpy=np.__version__,modules={m.__name__:file_sha(inspect.getfile(m)) for m in modules}))

class Memo:
    """Bounded checked metadata: serialized result bytes, not source audio.

    Snapshot loading checks both contents and the exact producer version.
    Only a caller-owned, configured report/cache destination may be passed.
    """
    def __init__(self,version,*,limit=8192,byte_limit=24*1024**2):
        self.version=version; self.limit=limit; self.byte_limit=byte_limit
        self.rows=OrderedDict(); self.bytes=0; self.count=Counter()
    def key(self,kind,binding): return digest([self.version,kind,binding])
    def get(self,key):
        if key not in self.rows: self.count['miss']+=1; return None
        self.rows.move_to_end(key); self.count['hit']+=1
        return json.loads(self.rows[key])
    def put(self,key,value):
        payload=encode(value)
        if len(payload)>self.byte_limit: return
        if key in self.rows: self.bytes-=len(self.rows.pop(key))
        self.rows[key]=payload; self.bytes+=len(payload)
        while len(self.rows)>self.limit or self.bytes>self.byte_limit:
            _,old=self.rows.popitem(last=False); self.bytes-=len(old)
            self.count['evicted']+=1
    def snapshot(self):
        entries=[dict(key=k,value=json.loads(v),checksum=hashlib.sha256(v).hexdigest()) for k,v in self.rows.items()]
        return dict(version=self.version,entries=entries,checksum=digest(entries))
    def restore(self,document):
        if document.get('version')!=self.version: return 0
        entries=document['entries']
        if len(entries)>self.limit or digest(entries)!=document['checksum']: raise ValueError('Index snapshot integrity mismatch')
        expected=[]
        for item in entries:
            key=item['key']; value=item['value']
            if len(key)!=64 or digest(value)!=item['checksum']: raise ValueError('Index result checksum mismatch')
            expected.append((key,value))
        for key,value in expected: self.put(key,value)
        return len(expected)

@dataclass(frozen=True)
class Attack:
    frame: int
    nominal_frame: int|None
    kind: str
    confidence: float|None
    uncertainty_frames: int|None
    evidence_sha256: str
    strength: float|None = None
    level: float|None = None

class AttackIndex:
    """Observed coordinates in one exact prepared source timeline.

    Multiple observations are deliberately retained; they are not silently
    snapped to a beat or merged across source variants/pitch edits. A missing
    event is UNKNOWN, never evidence that there is no percussion.
    """
    def __init__(self,prepared_sha256,rate,observations=()):
        if len(prepared_sha256)!=64 or type(rate)is not int or rate<8000: raise ValueError('Invalid attack source binding')
        self.prepared_sha256=prepared_sha256; self.rate=rate
        self.events=tuple(sorted(set(observations),key=lambda a:(a.frame,a.kind,a.evidence_sha256)))
        self.frames=tuple(a.frame for a in self.events)
    def window(self,first,last):
        return self.events[bisect_left(self.frames,first):bisect_left(self.frames,last)]
    def repeated(self,first,last,copies,edit_sha256):
        if not 0<=first<last or type(copies)is not int or not 1<=copies<=4: raise ValueError('Invalid loop geometry')
        if (last-first)*copies>60*self.rate: raise ValueError('Loop exceeds original sixty-second cap')
        before=[a for a in self.events if a.frame<last]; width=last-first
        def shifted(a,n):
            return Attack(a.frame+n,None if a.nominal_frame is None else a.nominal_frame+n,a.kind,a.confidence,None,a.evidence_sha256,a.strength,a.level)
        edited=before+[shifted(a,width*k) for k in range(1,copies+1) for a in self.window(first,last)]
        edited += [shifted(a,width*copies) for a in self.events if a.frame>=last]
        # This is a projected timeline, not an actual prepared PCM identity.
        return AttackIndex(digest([self.prepared_sha256,'unverified-loop',edit_sha256,first,last,copies]),self.rate,edited)

class FrameMap:
    """The actual integer source/output anchors of the original renderer."""
    def __init__(self,anchors,trim_start_frame,rate):
        self.x=tuple(a['source_frame'] for a in anchors); self.y=tuple(a['output_frame'] for a in anchors)
        if len(self.x)<2 or any(type(z)is not int for z in self.x+self.y) or any(b<=a for a,b in zip(self.x,self.x[1:])) or any(b<=a for a,b in zip(self.y,self.y[1:])):
            raise ValueError('Actual map must be strictly monotone integer anchors')
        self.trim=int(trim_start_frame); self.rate=rate
        self.key=digest([self.x,self.y,self.trim,rate])
    def coordinate(self,source_frame):
        x=source_frame-self.trim
        if x<self.x[0] or x>self.x[-1]: return None
        i=min(len(self.x)-2,bisect_right(self.x,x)-1)
        numerator=(x-self.x[i])*(self.y[i+1]-self.y[i]); denominator=self.x[i+1]-self.x[i]
        # Exact integer quotient and conservative enclosing sample interval.
        q,r=divmod(numerator,denominator)
        return self.y[i]+q,self.y[i]+q+bool(r)
    def project(self,index:AttackIndex,*,output_origin=0):
        if self.rate!=index.rate: raise ValueError('Source and warp sample rate mismatch')
        points=[]
        for event in index.window(self.trim+self.x[0],self.trim+self.x[-1]+1):
            position=self.coordinate(event.frame)
            low=high=None
            if event.uncertainty_frames is not None:
                a=self.coordinate(event.frame-event.uncertainty_frames); b=self.coordinate(event.frame+event.uncertainty_frames)
                if a is not None and b is not None: low=a[0]+output_origin; high=b[1]+output_origin
            points.append(dict(source_frame=event.frame,nominal_source_frame=event.nominal_frame,kind=event.kind,
                predicted_frame_interval=[position[0]+output_origin,position[1]+output_origin],
                native_uncertainty_interval=None if low is None else [low,high],
                confidence=event.confidence,evidence_sha256=event.evidence_sha256,strength=event.strength,level=event.level))
        return dict(state='UNKNOWN',map_sha256=self.key,prepared_sha256=index.prepared_sha256,points=points,
                    hard_reject=False,reason='Nominal time-map arithmetic cannot bound backend displacement or final recognition')

def nominal_collisions(a,b,rate,*,tolerance_seconds=.003):
    """Linear sorted two-pointer nearest neighbours, risk only (not a veto)."""
    left=sorted((p['predicted_frame_interval'][0] for p in a['points']))
    right=sorted((p['predicted_frame_interval'][0] for p in b['points']))
    tolerance=rate*tolerance_seconds; j=0; nearest=[]
    for frame in left:
        if not right: break
        while j+1<len(right) and abs(right[j+1]-frame)<abs(right[j]-frame): j+=1
        nearest.append(abs(right[j]-frame))
    return dict(state='UNKNOWN',hard_reject=False,observed_pairs=len(nearest),
                nominal_within_tolerance=sum(v<=tolerance for v in nearest),
                maximum_nearest_ms=max(nearest,default=0)*1000/rate if nearest else None)

class CueIndex:
    def __init__(self,record,engine,*,confidence=.75,rate=48000,cache=None):
        self.source_sha256=source_sha(record); self.record=source_view(record); self.engine=engine
        self.confidence=confidence; self.rate=rate
        self.binding=digest([self.source_sha256,self.record,confidence,rate])
        self.cache=cache; self.grid=engine.inspect_grid(self.record,confidence)
        self.beat_frames=tuple(round(float(x)*rate) for x in self.grid.beats)
        self.bar_frames=tuple(round(float(x)*rate) for x in self.grid.bars)
        # Precomputed available metrical spans are indexing aids, not proof of
        # a chorus or an audible percussion event.
        self.phrase_starts={n:tuple(self.bar_frames[:-n]) for n in (1,2,4,8,16,32)}
        self.windows=Counter()
    def window(self,role,bars,cue):
        key=self.cache.key('locked_window',[self.binding,role,bars,float(cue)]) if self.cache else None
        if self.cache:
            hit=self.cache.get(key)
            if hit is not None: self.windows['reused']+=1; return hit
        self.windows['produced']+=1
        try:
            if not self.grid.usable and not self.engine.local_validation_possible(self.record,self.grid):
                result={'state':'required_unknown','reason':self.grid.reason}
            else:
                w=self.engine.select_window(self.record,self.grid,region=role,count=bars,target_bpm=self.record['bpm'],sample_rate=self.rate,
                    locked_cue_seconds=cue,max_trim_seconds=self.record['duration'],max_local_warp_change=.15,minimum_grid_confidence=self.confidence)
                result={'state':'fits','start':float(w.times[0]),'end':float(w.times[-1]),'beats':w.times.tolist(),'cue':cue}
        except self.engine.NativeWindowError as err:
            result={'state':'fixed_input_rejection','reason':str(err)}
        if self.cache:self.cache.put(key,result)
        return result
    def local_features(self,start,end,record,profile=None):
        # Local energy/vocal/tonal activity are measured proxies only. No local
        # chroma, phase or harmonics are inferred from global keys.
        def mean(rows,field):
            values=[float(x[field]) for x in rows if start<=x.get('time',-1)<end and field in x]
            return sum(values)/len(values) if values else None
        s=record.get('structure',[]); v=record.get('vocal_stem',{}).get('profile',[])
        p=(profile or {}).get('rows',[]) if (profile or {}).get('executed')is True else []
        return dict(state='UNKNOWN',energy=mean(s,'energy'),tonal_activity=mean(s,'tonal_activity_proxy'),
                    vocal_risk=mean(v,'foreground_risk'),bass_dbfs=mean(p,'bass_dbfs'),
                    local_chroma=None,phase_collision=None,hard_reject=False)

class LocalWarpMemo:
    """Drop only the unrelated programme context from the exact warp key.

    The pinned original _warp_anchors reads record.bpm and record.downbeats;
    its helper calls depend on the full head/tail windows, all kwargs and
    timing/sync modules. Audio and final deck identity are independent gates.
    """
    def __init__(self,original,cache):
        self.original=original; self.cache=cache; self.hits=0;self.misses=0
        source=inspect.getsource(original)
        # A future implementation reading any other record field is not allowed
        # to use this narrower key until explicitly reviewed.
        import ast
        tree=ast.parse(source); accesses=[]
        for node in ast.walk(tree):
            if isinstance(node,ast.Name) and node.id=='record': accesses.append(node)
        parents={c:p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}
        for n in accesses:
            p=parents[n]; g=parents.get(p)
            if not (isinstance(p,ast.Attribute) and p.attr=='get' and isinstance(g,ast.Call) and len(g.args)==1 and isinstance(g.args[0],ast.Constant) and g.args[0].value in ('bpm','downbeats')):
                raise ValueError('Original warp record dependency changed; exact local optimization unavailable')
    def key(self,record,kwargs):
        # Exact binary numeric identity, never deserialized. This avoids copying
        # all clock arrays/dicts through JSON on every lookup. Version binds
        # original code and NumPy; differences can only reduce hit rate.
        import pickle
        return hashlib.sha256(pickle.dumps((self.cache.version,'warp_frames',record.get('bpm'),record.get('downbeats'),kwargs),protocol=5)).hexdigest()
    def frames(self,original,context,record,**kwargs):
        if original is not self.original: return original(record,**kwargs)['output_frames']
        key=self.key(record,kwargs); result=self.cache.get(key)
        if result is not None: self.hits+=1; return result['frames']
        # Never cache unexpected exceptions as musical refusals.
        self.misses+=1; result=original(record,**kwargs)['output_frames'];self.cache.put(key,dict(frames=result));return result

class CuePool:
    """Reuse immutable source views across fresh per-method analyzers.

    Record mutations are checked against the owned snapshot, including actual
    grid arrays and filtered CUE list. No Python object-id-only key.
    """
    def __init__(self,engine,memo,maximum=64):
        self.engine=engine;self.memo=memo;self.maximum=maximum;self.handles=OrderedDict();self.count=Counter()
    def resolve(self,record):
        key=(record['id'],source_sha(record)); old=self.handles.get(key)
        def same(k):
            if (k in old.record)!=(k in record):return False
            if k not in record:return True
            try:return bool(old.record[k]==record[k])
            except (ValueError,TypeError):return encode(old.record[k])==encode(record[k])
        if old is not None and all(same(k)for k in WINDOW_FIELDS):
            self.handles.move_to_end(key);self.count['source_hit']+=1;return old
        index=CueIndex(record,self.engine,cache=self.memo);self.handles[key]=index;self.handles.move_to_end(key);self.count['source_build']+=1
        while len(self.handles)>self.maximum:self.handles.popitem(last=False)
        return index

def make_analyzer_class(original_class,pool):
    """Drop-in FastAnalyzer for a new isolated finite-search engine instance."""
    class IndexedAnalyzer(original_class):
        def _window(self,r,role,bars,cue):
            return pool.resolve(r).window(role,bars,cue)
    return IndexedAnalyzer

def method_checks(node,window_a,window_b,features_a,features_b,*,projection=None,loop=None):
    """Scope each first-stage condition to the method's actual operating mode.

    A fixed-window refusal does not reject a different CUE or a whole rung.
    Thresholds for effects/energy/voices remain the original producers' gates;
    missing measurements and mathematical projection are not acoustic vetoes.
    """
    method=node['method'];native=method in ('native_switch','echo_bridge','vinyl_exit')
    changing=method.startswith(('loop_','pitch_')) or method=='riff_support'
    windows=[window_a,window_b];checks={}
    checks['native_grid']={'state':'UNKNOWN' if native or changing or any(w.get('state')=='required_unknown' for w in windows) else ('REJECT' if any(w.get('state')=='fixed_input_rejection' for w in windows) else 'PASS'),
                           'scope':'fixed candidate only; actual edited source and alternative CUEs remain eligible'}
    checks['source_local_proxies']={'state':'UNKNOWN','outgoing':features_a,'incoming':features_b}
    checks['attack_projection']=projection or {'state':'UNKNOWN','reason':'No exact actual map and observed source fronts for both windows'}
    checks['protected_material_and_playback']={'state':'UNKNOWN','reason':'Original complete-deck/chapter audit required'}
    if not native:
        checks.update({k:{'state':'UNKNOWN'} for k in ('shared_clock_and_tempo_limits','bass_handoff','spectral_competition','local_harmony','vocal_competition','gain_geometry')})
        from source_features import pair_advice
        checks['local_advisory']=pair_advice(features_a,features_b,semitones=node.get('semitones',0)or 0)
    if method.startswith('loop_') or method=='riff_support':
        checks['loop_seam']={'state':'UNKNOWN','projection':loop,'requires':'whole native phrase, same edit across streams, actual join/energy/phase'}
    if method.startswith('pitch_'):
        checks['pitch']={'state':'UNKNOWN','requires':'exact edited PCM, both neighbours, fresh source templates and local harmony'}
    if method in ('foreground_outgoing','foreground_incoming','instrumental_support'):checks['foreground']={'state':'UNKNOWN','requires':'aligned measured voice and continuous entry'}
    if method in ('sequential_drums','loop_rhythm_bed'):checks['percussion']={'state':'UNKNOWN','requires':'exact final deck percussion estimates and residual fronts'}
    if method=='echo_bridge':checks['echo']={'state':'UNKNOWN','requires':'native echo duration, headroom, energy and relative cue placement'}
    if method=='vinyl_exit':checks['vinyl']={'state':'UNKNOWN','requires':'native stretch/downshift geometry, source capacity, actual tail and entry'}
    if method=='native_switch':checks['terminal']={'state':'UNKNOWN','requires':'original full ladder accounting and valid bar CUE; no early switch'}
    return dict(state='REJECT' if checks['native_grid']['state']=='REJECT' else 'UNKNOWN',scope='fixed_candidate',check_results=checks,actual_audio_approved=False)

def source_ceiling_decision(ceiling,role,beats):
    """Necessary bound from the original pre-stretch source count policy.

    Only call with the exact, verified source_ceiling result for this map and
    source version. No extrapolation to another window. Original per-role
    verifier still executes; no new acoustic acceptance is implied.
    """
    row=ceiling.get('roles',{}).get(role,{})
    if row.get('complete')is not True or type(beats)is not int or beats<4:
        return dict(state='UNKNOWN',hard_reject=False,reason='No complete exact source ceiling')
    universe=row.get('universe_beats');possible=row.get('shared_grid_compatible_beats',row.get('possible_beats'))
    if not isinstance(universe,list) or not isinstance(possible,list) or any(type(b)is not int or b<1 for b in universe+possible) or len(set(universe))!=len(universe) or len(set(possible))!=len(possible) or not set(possible)<=set(universe):
        return dict(state='UNKNOWN',hard_reject=False,reason='Incomplete or malformed ceiling')
    direct=min(8,beats-1);coverage=max(8,math.ceil(.25*len(universe))) if len(universe)>=32 else 0;minimum=max(direct,coverage)
    fail=len(possible)<minimum
    return dict(state='REJECT' if fail else 'UNKNOWN',hard_reject=fail,available_upper_bound=len(possible),required_minimum=minimum,
                evidence_sha256=digest([ceiling,role,beats]),reason='Original exact source recognition upper bound; unchanged count requirement')

class ExactSourceProofs:
    """Retain original pre-stretch proofs at the finest safe dependency.

    The production caller constructs the binding from the same checked native
    source/control artifacts as the original verifier. No matching by CUE time
    alone and no inference from log wording, pitch labels or other windows.
    """
    REQUIRED=('prepared_content_sha256','source_observation_sha256','map_sha256','verifier_sha256','role','beats')
    def __init__(self,memo):self.memo=memo
    def key(self,binding):
        if set(binding)!=set(self.REQUIRED):raise ValueError('Incomplete exact source proof binding')
        for k in self.REQUIRED[:4]:
            h=binding[k]
            if not isinstance(h,str)or len(h)!=64 or any(c not in '0123456789abcdef'for c in h):raise ValueError('Invalid content proof hash')
        if binding['role']not in ('head','tail')or type(binding['beats'])is not int or binding['beats']<4:raise ValueError('Invalid source proof role/length')
        return self.memo.key('exact_source_ceiling',binding)
    def record(self,binding,ceiling):
        key=self.key(binding);value=source_ceiling_decision(ceiling,binding['role'],binding['beats'])
        self.memo.put(key,dict(binding=binding,ceiling=ceiling,verdict=value));return value
    def lookup(self,binding):
        row=self.memo.get(self.key(binding))
        if row is None:return dict(state='UNKNOWN',hard_reject=False,reason='No identical measured source proof')
        if row['binding']!=binding:raise ValueError('Source proof binding mismatch')
        value=source_ceiling_decision(row['ceiling'],binding['role'],binding['beats'])
        if value!=row['verdict']:raise ValueError('Source proof result mismatch')
        return value
