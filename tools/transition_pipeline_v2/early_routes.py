"""Move unchanged necessary final gates to earlier exact stages.

Route-independent recognized coverage requires only the two actual native
audits. Explicit whole-spectrum routing has deterministic faders and no
adaptive mid/foreground controls left after the original vocal handoff.
All accepted candidates still execute the original complete quality gates.
"""
from copy import deepcopy


def global_before_reads(clips,t):
    from superdj.transition_quality import reliability,coverage_failure_context,TransitionFailure
    report=reliability(clips,t)
    if not report['passed']:
        evidence=dict(passed=False,reliability=report,stage='exact_native_coverage_before_overlap_read',mixed_pcm_created=False)
        evidence.update(coverage_failure_context(evidence,t))
        raise TransitionFailure(t['from'],t['to'],'insufficient recognized rhythm coverage',evidence)


def whole_before_mix(a,b,rate,clips,t,style,phase,method):
    if method not in ('whole_wide_early','whole_wide_balanced','whole_early','whole_late') or not t.get('whole_spectrum_handoff'):return
    from superdj.transition_quality import local_reliability,coverage_failure_context,TransitionFailure
    if t.get('tempo_technique')!='shared_phase_sync':return
    # The original independent _mix_once whole branch always reports
    # inactive adaptive and percussion processing. The exact recorded gate
    # reads no other frequency metadata for explicit whole controls.
    effective=deepcopy(t);effective['frequency_processing']={'tonal_conflict_risk':False,'adaptive_mid_energy':{'applied':False}}
    local=local_reliability(clips,effective,a,b,rate,style=style,beat_phase=phase)
    if not local['passed']:
        evidence=dict(passed=False,local_rhythm_coverage=local,stage='exact_whole_route_coverage_before_blend',mixed_pcm_created=False)
        evidence.update(coverage_failure_context(evidence,t))
        raise TransitionFailure(t['from'],t['to'],'insufficient local rhythm coverage',evidence)


def install(module):
    """Install before the existing early_overlap.install() hook. This hook is
    deliberately narrow and pins exact implementation bodies in integration.
    """
    import inspect,linecache,hashlib
    from pathlib import Path
    from superdj import transition_quality,mixing,mid_energy,selective_mid
    from superdj_rebuild import routing
    pins=((module,'3b9da1cc5d133b2a3b3010cee7267585fc510e57beddfa3422ce5d6493394211'),
          (routing,'bfa88532edeea1c988c84d130a9888ecb6925ccab29c76fc5c66bbdd17b47659'),
          (transition_quality,'46e41008cd001b6ccc46cebcd2f6d30b815a901c22b45e14e90e05297749bafb'),
          (mixing,'4998a2649724f3a2d09414d3bee1a02ee0789601415f7cc97b53ec1bdcad0055'),
          (mid_energy,'8ecc5e5d17941ace15abce0af101b1fb209c301e597255a82d7ca0fa9c38ee3d'),
          (selective_mid,'900f2fc2bf5f3e5de410e9e21c9b1079b05b633cbfda179c8473384802800872'))
    if any(hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()!=expected for m,expected in pins):
        return False # Unknown kernel: use all original checks in original place.
    original=module.mix_candidate;text=inspect.getsource(original)
    start='    n=t[\'overlap_frames\'];a=mixer.read_region('
    mix='    mixed,frequency=_mix_once('
    if text.count(start)!=1 or text.count(mix)!=1:raise RuntimeError('Routing recipe binding changed')
    text=text.replace(start,'    global_before_reads(clips,t)\n'+start).replace(mix,'    whole_before_mix(a,b,rate,clips,t,style,phase,method)\n'+mix)
    filename=original.__code__.co_filename+'#early-route-gates'
    linecache.cache[filename]=(len(text),None,text.splitlines(True),filename)
    namespace=dict(original.__globals__,global_before_reads=global_before_reads,whole_before_mix=whole_before_mix)
    exec(compile(text,filename,'exec'),namespace);module.mix_candidate=namespace[original.__name__]
    return True
