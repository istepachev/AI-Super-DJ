"""Build a NEW qualified effect catalogue from completed real-control receipts.

This never changes the pinned stock catalogue or a consumed per-pair ladder.
It is the catalogue offered to a fresh dispatcher that explicitly registers
the new routes. Bass Swap is present as a conditional development method until
its real semantic CUE and local residual-percussion gates pass.
"""
from pathlib import Path
import hashlib,json

try:
    from . import qualified_echo_ladder as echo,qualified_echo_recipes as recipe,phrase_bass_swap_ladder as swap
    from .fresh_precise_timing import code_identity
except ImportError:
    import qualified_echo_ladder as echo,qualified_echo_recipes as recipe,phrase_bass_swap_ladder as swap
    from fresh_precise_timing import code_identity

GATES=('energy','impulse','voice','local','coverage','continuity','combined_front')


def _read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def _digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _verified(item,method):
    if item.get('method')!=method or item.get('passed') is not True:return False
    if not all(item.get(key,{}).get('passed') is True for key in GATES):return False
    result=item['combined_front']['result'];paired=result['paired_source_front_audit']
    if result.get('executed') is not True or float(paired['maximum_pair_error_seconds'])>.003:return False
    if method==recipe.LOOP:
        loop=item.get('loop',{});rows=loop.get('wet_clock_audits',[])
        if loop.get('native_join',{}).get('passed') is not True or len(rows)!=2 or any(r['recognized']<8 or r['maximum_error_seconds']>.003 for r in rows):return False
    return True


def build(base,controls_ab,control_vocal,swap_control=None):
    original=_read(base);ab=_read(controls_ab);v=_read(control_vocal)
    entries={m.get('method'):m for m in [*ab['methods'],v]}
    if not all(_verified(entries.get(method,{}),method)for method in recipe.METHODS):raise ValueError('Missing passing real portable route; catalogue not certified')
    dispatchers={method:echo.dispatch_candidate for method in recipe.METHODS};dispatchers[swap.METHOD]=swap.dispatch_candidate
    # These automatic flags are scoped to an explicitly bound fresh dispatcher
    # with the verified route contract. An old engine must not load this file.
    nodes=echo.extend_fresh_effect_catalogue(original['variants'],fresh_build=True,dispatchers=dispatchers,qualified_methods=recipe.METHODS,qualified_phrase_swap=False)
    swap_evidence=None
    if swap_control is not None:
        source=_read(swap_control);w=source['methods'][0]
        if (w.get('method')!=swap.METHOD or w.get('passed') is not True or w.get('production_qualified') is not False
                or w.get('stock_timing_tolerance_seconds')!=.003 or w['routing']['maximum_simultaneous_bass_gain_product']!=0
                or w['actual_blended_timing'].get('executed') is not True
                or not all(w.get(k,{}).get('passed') is True for k in ('full_deck_timing','actual_own_routed_timing','local_rhythm_coverage','energy','vocals','impulse'))):
            raise ValueError('Bass Swap real technical acoustic proof incomplete')
        swap_evidence={'path':str(swap_control),'sha256':_digest(swap_control),'real_acoustic_passed':True,
            'semantic_phrase_verified':False,'elapsed_seconds':source['elapsed_seconds'],'listening_file':w['listening_file'],
            'first_beat':w['phrase_boundary']['beat'],'source_percussion_gain_overlap':w['routing']['maximum_simultaneous_bass_gain_product'],
            'own_recognized':{role:len(side['owned_recognized_beats'])for role,side in w['local_rhythm_coverage']['per_deck'].items()}}
        for node in nodes:
            if node['method']==swap.METHOD:
                node['status']='real_technical_audio_qualified_awaiting_verified_semantic_CUE';node['actual_audio_status']='all_real_technical_acoustic_checks_passed_on_unreviewed_downbeat';node['technical_audio_qualified']=True;node['semantic_CUE_qualification_required']=True
    assert [n['variant_id']for n in nodes if n['method']not in {*recipe.METHODS,swap.METHOD}]==[n['variant_id']for n in original['variants']]
    folder=Path(__file__).resolve().parent;timing_id,timing_files=code_identity();effect_files={p:_digest(folder/p)for p in ('qualified_echo_ladder.py','qualified_echo_recipes.py','rhythm_loop_effect.py','phrase_bass_swap.py','phrase_bass_swap_ladder.py','reviewed_effect_catalogue.py')}
    return {**original,'variants':nodes,'release':{'name':'reviewed-transition-extensions-20261128','fresh_only':True,
        'automatic_flags_require_explicit_fresh_dispatch_binding':True,'live_programme_modified':False,'original_catalogue_sha256':_digest(base),
        'original_count':len(original['variants']),'new_count':len(nodes),'active_with_fresh_dispatch':sum(bool(n.get('automatic_allowed'))for n in nodes),
        'real_controls':[{'path':str(p),'sha256':_digest(p)}for p in (controls_ab,control_vocal)],
        'qualified_echo_methods':[{ 'method':m,'pcm_sha256':entries[m]['pcm_sha256'],'combined_max_error_seconds':entries[m]['combined_front']['result']['paired_source_front_audit']['maximum_pair_error_seconds'],'real_dispatch_elapsed_seconds':entries[m]['seconds'] if 'seconds' in entries[m] else v['elapsed_seconds']}for m in recipe.METHODS],
        'phrase_swap_automatic':False,'phrase_swap_reason':'needs verified verse/chorus boundary and explicit fresh preblend dispatch; technical audio passed' if swap_evidence else 'needs verified verse/chorus boundary and a real candidate passing residual local rhythm coverage','phrase_swap_technical_control':swap_evidence,
        'effective_timing_identity':timing_id,'timing_files_sha256':timing_files,'effect_files_sha256':effect_files,
        'quality_tolerance_seconds':.003,'maximum_attempts_per_variant':1,'terminal_method':'native_switch'}}


def main():
    from argparse import ArgumentParser
    parser=ArgumentParser();parser.add_argument('base',type=Path);parser.add_argument('controls_ab',type=Path);parser.add_argument('control_vocal',type=Path);parser.add_argument('--swap-control',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args();value=build(args.base,args.controls_ab,args.control_vocal,args.swap_control)
    if args.output:
        # Runtime resource/workspace validation is performed by the caller.
        # This tool writes exactly one declared fresh compact result, never
        # overwriting the base catalogue or another programme's result.
        with args.output.open('x',encoding='utf8')as stream:json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(value['release'],ensure_ascii=False,indent=2))


if __name__=='__main__':main()
