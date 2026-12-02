"""Generic exact outgoing chapter search for an independent native-start deck.

Unlike the old one-pair proof, the input is the actual source, not a historical
track ID. An unrecognized original geometry failure is UNKNOWN. A complete
negative has a conservative sample-rounding margin and is bound to the exact
original timing kernel. It is never a new acoustic acceptance.
"""
from pathlib import Path
from collections import Counter,OrderedDict
from copy import deepcopy
import hashlib,inspect,math,pickle

KERNEL='34bd7627415505c062695e06dbb7d9d9d9553c4b9188c419047bc90e540b02dc'
FROZEN='1593ce790e7887fa78e678c1e225cbc4efd07a4fe2a49e4b90d322ea642b8a9e'
STOCK_RENDER='92e9627e583292af7012eea5b3eac22d656d081a4da20d9c5635164b3ef8c134'
STOCK_SYNC='62f844c009158146bdd122a6dc8408d98dee04851f61b6434ce06c137a4af57f'
_CACHE=OrderedDict();METRICS=Counter()

def sha(path):
    with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()

def run(plan,rows,pair,node,controls,*,minimum_chapter=179.95,base_sha256=None,engine=None):
    from superdj import render,sync
    from superdj.sync import shared_clock
    from nominal_beat_prefix import BeatPrefix,REASON
    bars=node.get('bars');method=node['method']
    if type(bars)is not int or bars<1 or method.startswith('loop_')or method in ('riff_support','native_switch','vinyl_exit','echo_bridge'):return None
    root=Path(engine)if engine else Path(__file__).parent
    if base_sha256 is None or sha(root/'geometry_base.py')!=base_sha256 or sha(root/'frozen_render.py')!=FROZEN:return None
    if sha(inspect.getfile(render))!=STOCK_RENDER or sha(inspect.getfile(sync))!=STOCK_SYNC:return None
    kernel=hashlib.sha256(''.join(inspect.getsource(f)for f in(render._grid,render._select_window,render._warp_anchors)).encode()).hexdigest()
    if kernel!=KERNEL:return None
    if controls.get('sample_rate')!=48000 or controls.get('sync_max_change',.4)!=.4 or controls.get('minimum_grid_confidence',.75)!=.75:return None
    a,b=pair;by={r['id']:r for r in rows};r=by[a];section=plan['sections'][a];at=plan['order'].index(a);previous=plan['edges'][at-1]if at else None
    if previous and (previous.get('transition_policy')not in ('native_switch','finite_echo','finite_vinyl')or previous.get('finite_placeholder')):return None
    if r['duration']<180 or r.get('playback_intent')or not 60<=minimum_chapter<=179.95+1e-6:return None
    rate=48000;local=controls.get('max_local_warp_change',.15);ramp=controls.get('tempo_ramp_seconds',15.);start=float(section['start']);bpm=r['bpm']
    if not 0<local<.5 or not math.isfinite(ramp):return None
    try:grid=render._grid(r,.75)
    except render.RenderError:return None
    if not(grid[0]or render._local_validation_possible(r,grid)):return None
    clock=shared_clock(bpm,by[b]['bpm'],bars*4,rate)
    key=hashlib.sha256(pickle.dumps((kernel,base_sha256,FROZEN,r,start,clock,local,ramp,bars,minimum_chapter),protocol=5)).hexdigest()
    if key in _CACHE:METRICS['cache_hit']+=1;_CACHE.move_to_end(key);return deepcopy(_CACHE[key])
    METRICS['cache_miss']+=1;points=grid[3]if bars==1 else grid[2];bar_frames={round(float(x)*rate)for x in grid[3]}
    max_value=None;checked=unknown=0;reasons=Counter();valid=[]
    try:prefix=BeatPrefix(grid[2],bpm,local)if bars>1 else None
    except(ValueError,TypeError):prefix=None
    known={REASON,'Head and tail overlaps intersect; shorter transitions are required','Locked cue does not leave a complete transition window','Native beat-count boundary exceeds permitted trim limits','Locked cue is not on the supplied beat grid; review it instead of moving it','Locked cue is not on the supplied downbeat grid; review it instead of moving it','Planned musical tempo change exceeds the per-deck limit','No body remains for a continuous tempo ramp outside the overlaps'}
    for cue in map(float,points):
        if not start<cue<=r['duration']:continue
        checked+=1
        if prefix is not None:
            proof=prefix.check(cue=cue,region='tail',beat_count=bars*4,sample_rate=rate,duration=r['duration'],max_trim_seconds=r['duration'])
            if proof and proof['state']=='REJECT':reasons[REASON]+=1;METRICS['exact_interval_prefix_refusals']+=1;continue
        try:
            tail=render._select_window(r,grid,region='tail',count=bars,beat_count=None if bars==1 else bars*4,locked_cue_seconds=cue,target_bpm=bpm,sample_rate=rate,max_trim_seconds=r['duration'],max_local_warp_change=local,minimum_grid_confidence=.75)
            tail.clock=clock;tail.frames=clock['frames']
            warp=render._warp_anchors(r,trim_start=start,trim_end=cue,source_frames=round((cue-start)*rate),sample_rate=rate,head=None,tail=tail,max_tempo_change=.4,max_local_warp_change=local,tempo_ramp_seconds=ramp)
            chapter=(warp['output_frames']-clock['frames'])/rate
            max_value=chapter if max_value is None else max(max_value,chapter)
            if minimum_chapter<=chapter<=240.05 and round(cue*rate)in bar_frames:valid.append(dict(cue=cue,chapter_seconds=chapter))
        except render.RenderError as exc:
            text=str(exc);reasons[text]+=1
            if text not in known and not(text.startswith('No stable ')and 'window within the permitted trim/correction limits'in text)and not(text.startswith('Local timing correction ')and ' exceeds 'in text):unknown+=1
    if not checked:return None
    context=dict(source_id=a,source_and_nominal_frame_inputs_sha256=key,kernel_sha256=kernel,bars=bars,source_start=start,source_duration=r['duration'],previous_has_no_shared_head=True,
        every_source_anchor_tested=checked,anchor_kind='downbeat'if bars==1 else'beat',maximum_nominal_chapter_seconds=max_value,rounding_margin_seconds=.01,original_normal_recipe_minimum_chapter_seconds=minimum_chapter,
        numeric_refusals=dict(reasons),unknown_anchors=unknown,scope='necessary unchanged nominal chapter capacity; no acoustic result')
    result=dict(context=context,viable_bar_cues=valid,impossible=not unknown and (max_value is None or max_value+.01<minimum_chapter))
    _CACHE[key]=deepcopy(result)
    while len(_CACHE)>128:_CACHE.popitem(last=False)
    return result

def hints(result,low,high,target):
    if not result:return[]
    return sorted((x['cue']for x in result['viable_bar_cues']if low<=x['cue']<=high),key=lambda x:abs(x-target))
