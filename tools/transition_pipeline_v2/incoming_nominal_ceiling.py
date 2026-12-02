"""A strict complete incoming-CUE nominal interval ceiling.

Every non-loop explicit SYNC selector candidate locks the incoming boundary
either to its saved original start, to a saved CUE <= the selector trim cap,
or to a bar point inside that cap. The entire native beat array in that
interval (plus the original start and grid tolerance) is a conservative
superset of all possible closest locked beat anchors. If NONE of the anchors
can supply all mandatory native intervals, every such geometry fails the
unchanged stock explicit-beat window, independently of the adjacent edge.
No acoustic or quality claim; UNKNOWN/PASS never prevents trying a variant.
"""
from pathlib import Path
from collections import OrderedDict,Counter
import ast,hashlib,inspect,math
import numpy as np

SELECTORS={
    ('finite_search.py','FiniteSearch','candidate'):'e6188e874bac37127bda0ecab13e432d3813e10d4fba1516062f5eb6a9978111',
    ('geometry_base.py','FiniteSearch','candidate'):'835072bc77e5c0d43fa38493c3a1dc5eabc724e5a95011376573a6b55a0ea90f',
    ('fast_preflight.py','FastAnalyzer','select_candidate'):'95aeef27fea3ef018313b22287e89fa86d67b0ea389f337d398e52d72b0cf099',
}
PAIR_ANALYZER='f44c46d52c179e3601c00fdf6b591fd32f996ad0523802792e9742f503672903'
WARP_KERNEL='25b1159007aed30b81acb537827610628376bc6b70374cd5657593c17f43e65e'
GRID_KERNEL='fbc8f889f20e356112e414add2ee9b8e3b7ec7389cf6eeb1a2ee6ebbe1557444'
_VERIFY={};_CACHE=OrderedDict();METRICS=Counter()

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def method_ast(p,cls,name):
    tree=ast.parse(Path(p).read_text('utf8'));n=next(n for n in tree.body if getattr(n,'name',None)==cls);fn=next(n for n in n.body if getattr(n,'name',None)==name)
    return hashlib.sha256(ast.dump(fn,include_attributes=False).encode()).hexdigest()

def enabled(engine,cat):
    from superdj import render
    engine=Path(engine);cat=Path(cat);bind=(str(engine),str(cat))
    if bind not in _VERIFY:
        try:
            ok=all(method_ast((cat if filename=='fast_preflight.py'else engine)/filename,cls,method)==pin for(filename,cls,method),pin in SELECTORS.items())
            ok=ok and sha(engine/'pair_local_analyzer.py')==PAIR_ANALYZER
            ok=ok and hashlib.sha256(inspect.getsource(render._select_window).encode('utf8')).hexdigest()==WARP_KERNEL and hashlib.sha256(inspect.getsource(render._grid).encode('utf8')).hexdigest()==GRID_KERNEL
        except (OSError,StopIteration,SyntaxError,TypeError,AttributeError):ok=False
        _VERIFY[bind]=ok
    return _VERIFY[bind]

def evaluate(record,section,bars,controls):
    from superdj import render
    from nominal_beat_prefix import BeatPrefix
    if type(bars)is not int or not 2<=bars<=64:return None
    rate=controls.get('sample_rate');limit=controls.get('max_local_warp_change',.15)
    if rate!=48000 or not isinstance(limit,(int,float))or not 0<limit<.5 or controls.get('allow_hard_cut')or controls.get('allow_unverified'):return None
    try:
        duration=float(record['duration']);seed=float(section['start']);cap=max(float(controls['max_intro_trim_seconds']),max(0.,duration-180.));upper=max(cap,seed)
        if not all(map(math.isfinite,(duration,cap,seed,upper)))or duration<=0:return None
        grid=render._grid(record,.75);index=BeatPrefix(grid[2],record['bpm'],limit)
    except (ValueError,TypeError,KeyError,OverflowError,render.RenderError):return None
    tol=1/rate+1e-6;bound=bars*4
    lo=int(np.searchsorted(index.beats,-tol,side='left'));hi=int(np.searchsorted(index.beats,min(duration,upper)+tol,side='right'))
    # Do not use the source duration to restrict the original seed if a
    # historical plan has an invalid value: it remains an ordinary refusal.
    if upper>duration:hi=int(np.searchsorted(index.beats,upper+tol,side='right'))
    if hi<=lo:return None
    key=(index.binding,lo,hi,bound,rate,float(limit),duration,upper)
    if key in _CACHE:
        METRICS['cache_hit']+=1;_CACHE.move_to_end(key);cached=_CACHE[key]
        return dict(impossible=cached['impossible'],context={**cached['context'],'source_id':record['id'],'original_selector_trim_cap_seconds':cap,'original_seed_seconds':seed})
    METRICS['cache_miss']+=1;positions=np.arange(lo,min(hi,len(index.beats)-bound),dtype=np.int64)
    invalid=positions[(index.prefix[positions+bound]-index.prefix[positions])>0]if len(positions)else positions
    viable=len(positions)-len(invalid);reason_counts=dict(native_interval_limit=int(len(invalid)),incomplete_required_window=int((hi-lo)-len(positions)))
    context=dict(source_id=record['id'],source_beat_geometry_sha256=index.binding,required_beats=bound,original_selector_trim_cap_seconds=cap,original_seed_seconds=seed,conservative_superset_upper_seconds=upper,grid_tolerance_seconds=tol,range_of_native_anchor_indices=[lo,hi],all_anchor_count=hi-lo,complete_window_anchor_count=int(len(positions)),viable_anchor_count=int(viable),refusals=reason_counts,stock_window_kernel_sha256=WARP_KERNEL,stock_grid_kernel_sha256=GRID_KERNEL,selector_ast_sha256=dict((f'{f}:{m}',x)for(f,_,m),x in SELECTORS.items()),scope='Exact superset of every incoming locked CUE; original explicit beat-count native interval prerequisite only, no acoustic verdict')
    result=dict(impossible=viable==0,context=context);_CACHE[key]=result
    while len(_CACHE)>256:_CACHE.popitem(last=False)
    return result

def refusal(engine,cat,plan,rows,pair,node,controls):
    method=node['method'];bars=node.get('bars')
    if method.startswith('loop_')or method in ('riff_support','native_switch','echo_bridge','vinyl_exit')or not enabled(engine,cat):return None
    record=next(r for r in rows if r['id']==pair[1]);result=evaluate(record,plan['sections'][pair[1]],bars,controls)
    if not result or not result['impossible']:return None
    # Recreate only the envelope values specific to this call; the reusable
    # interval proof is keyed by the same source and entire anchor range.
    from strict_ladder import digest
    context=result['context'];return dict(kind='explicit_source_contract',proof_sha256=digest(context),variant_id=node['variant_id'],context=context,reason='No incoming locked CUE in the complete selector superset can provide the required original native beat intervals; gain or later outgoing geometry cannot repair this nominal prerequisite')
