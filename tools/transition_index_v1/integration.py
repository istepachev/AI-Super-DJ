"""Opt-in integration for a *new* isolated finite-search build.

Nothing is installed by importing this module. The caller constructs its own
search with the returned local adapter. Old set and journal stay immutable.
"""
from local_index import Memo,CuePool,LocalWarpMemo,ExactSourceProofs,make_analyzer_class,engine_version

def new_index():
    from superdj import render,sync,timing_safety
    from superdj_rebuild import native_windows
    import candidate_survey,percussion_scan,source_features
    version=engine_version(render,sync,timing_safety,native_windows,candidate_survey,percussion_scan,source_features)
    memo=Memo(version)
    return memo,CuePool(native_windows,memo),LocalWarpMemo(render._warp_anchors,memo)

def configure_isolated_search(search_class,fast_analyzer_class):
    """Create per-build components. Use only with the audited finite planner.

    Its existing global geometry/authority/source/quality gates are untouched.
    The private planner must assign IndexedAnalyzer to its FastAnalyzer name
    in the new isolated module and construct IndexedSearch, as in README.
    """
    memo,pool,warp=new_index()
    class IndexedSearch(search_class):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.warp_memo=warp
    base_analyzer=make_analyzer_class(fast_analyzer_class,pool)
    class IndexedAnalyzer(base_analyzer):
        def _window(self,r,role,bars,cue):
            if (self.inspect is not pool.engine.inspect_grid or self.select is not pool.engine.select_window
                    or self.local_possible is not pool.engine.local_validation_possible or self.WindowError is not pool.engine.NativeWindowError):
                return fast_analyzer_class._window(self,r,role,bars,cue)
            return super()._window(r,role,bars,cue)
    return IndexedSearch,IndexedAnalyzer,memo,pool,warp

def install_in_isolated_module(module,*,invariant_module=None):
    """Explicitly attach to a new module instance, never the completed engine."""
    from pathlib import Path
    from superdj import render,sync
    from candidate_survey import SourceSurvey
    path=Path(module.__file__).resolve()
    # The boundary is the completed-result/checkpoint marker, not a particular
    # workstation's historical task name. Do not patch a completed engine.
    if any((path.parent / name).exists() for name in ('RESULT.json','ASSEMBLY_READY.json','POSTPREMIX_V3_RETIREMENT.json')):
        raise ValueError('The completed historical build is immutable')
    if invariant_module is not None:
        other=Path(invariant_module.__file__).resolve()
        if other.parent!=path.parent:raise ValueError('Both modules must belong to the same new isolated engine')
    cls,analyzer,memo,pool,warp=configure_isolated_search(module.FiniteSearch,module.FastAnalyzer)
    module.FastAnalyzer=analyzer;module.FiniteSearch=cls
    survey=SourceSurvey(render,sync,memo,warp)
    if invariant_module is not None:
        invariant_module.INDEXED_SOURCE_SURVEY=survey
    return dict(memo=memo,pool=pool,warp=warp,survey=survey,source_proofs=ExactSourceProofs(memo))

def transform_candidate_source(source):
    """Mechanical guarded patch of the original select_once nested CUE loop.

    Apply only to a separately created future engine source file. The original
    order, bad() predicate and fixed-window criteria are left intact.
    """
    old="""   for a in pools[0]:
    for b in pools[1]:
     trial={**chosen,'outgoing_cue':a,'incoming_cue':b}
     if bad(trial):continue
     if analyzer._window(analyzer.records[pair[0]],'tail',row['bars']or 1,a)['state']!='fits':continue
     if analyzer._window(analyzer.records[pair[1]],'head',row['bars']or 1,b)['state']!='fits':continue
     trial['selection']=chosen.get('selection',[])+[dict(reason='another supported phrase-grid cue after an exact prior native refusal',outgoing_cue=a,incoming_cue=b,audio_attempts=0)]
     return trial
   return chosen"""
    new="""   from candidate_survey import first_compatible_cues
   match,counts=first_compatible_cues(pools[0],pools[1],
       bad=lambda a,b:bad({**chosen,'outgoing_cue':a,'incoming_cue':b}),
       check_outgoing=lambda a:analyzer._window(analyzer.records[pair[0]],'tail',row['bars']or 1,a)['state'],
       check_incoming=lambda b:analyzer._window(analyzer.records[pair[1]],'head',row['bars']or 1,b)['state'])
   if match is not None:
    a,b=match;trial={**chosen,'outgoing_cue':a,'incoming_cue':b}
    trial['selection']=chosen.get('selection',[])+[dict(reason='another supported phrase-grid cue after an exact prior native refusal',outgoing_cue=a,incoming_cue=b,audio_attempts=0)]
    return trial
   return chosen"""
    if source.count(old)!=1:raise ValueError('Original candidate selector shape changed; review patch first')
    result=source.replace(old,new);compile(result,'isolated_indexed_finite_search.py','exec');return result

def transform_invariant_source(source):
    """Reuse exact nominal CUE survey *inside* the old terminal proof function.

    All original pins, context identity, eligible-mode rules, old refusal
    reasons and later exact source-proof matching remain. Any case not covered
    by the old recognized outcomes falls through to the original loop.
    """
    marker=" valid=[];reasons=Counter();tested=0\n known="
    if source.count(marker)!=1:raise ValueError('Original invariant survey shape changed; review patch first')
    patched=""" indexed=globals().get('INDEXED_SOURCE_SURVEY')
 if indexed is not None and cues:
  measured=indexed.run(r,next_bpm=by[b]['bpm'],trim_start=sec['start'],head=context['head'],incoming_frames=context['incoming_frames'],cues=cues,bars=bars,maximum_play_seconds=sec.get('maximum_play_seconds',300.),sample_rate=rate,max_tempo_change=.4,max_local_warp_change=.15,minimum_grid_confidence=.75,tempo_ramp_seconds=controls.get('tempo_ramp_seconds',15.))
  indexed_valid=[];indexed_reasons=Counter();compatible=len(measured['points'])==len(cues)
  original_known={'Head and tail overlaps intersect; shorter transitions required','Locked cue does not leave a complete transition window','Native beat-count exception exceeds timing correction limits'}
  if compatible and [point['cue'] for point in measured['points']]!=cues:compatible=False
  for point in measured['points']:
   if not compatible:break
   if point['state']=='PASS':indexed_valid.append(dict(cue=point['cue'],chapter_seconds=point['chapter_seconds']));continue
   if point['state'] not in ('REJECT','UNKNOWN'):compatible=False;break
   if 'output_frames' in point:
    played=point['played_seconds'];solo=point['solo_seconds'];chapter=point['chapter_seconds']
    if solo<8 or not 60<=played<=sec.get('maximum_play_seconds',300.)+.05:why='original body/full-play capacity'
    elif not 179.95<=chapter<=240.05:why='original normal-recipe chapter precondition'
    else:compatible=False;break
   else:
    why=point['reason']
    if why not in original_known and not(why.startswith('No stable ')and 'window within the permitted trim/correction limits' in why):
     # The same original producer has already raised this exact error for a
     # supplied CUE. The old loop returns None on it, not a musical refusal.
     # No second scan is needed; preserve that UNKNOWN outcome.
     if why!='CUE outside exact source span':return None
     compatible=False;break
   indexed_reasons[why]+=1
  if compatible:
   result=dict(context_sha256=identity,source_id=a,bars=bars,kernel_sha256=actual,all_legal_bar_and_saved_CUEs_tested=len(cues),valid=indexed_valid,numeric_refusals=dict(indexed_reasons),scope='necessary source-side nominal conditions of unchanged normal renderer; not universal acoustic impossibility')
   context['bars'][bars]=deepcopy(result);return result
"""
    result=source.replace(marker,patched+marker);compile(result,'isolated_indexed_source_invariant.py','exec');return result
