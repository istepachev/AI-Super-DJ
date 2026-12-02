"""Compile an actual V3 runtime update from a reviewed, completed code snapshot.

The default is read-only dry compilation. `stage` writes code ONLY to an
explicitly new isolated engine, before either packet/authority is generated.
No historical task data, native receipts, order, cache or READY files are
copied. The future normal bootstrap still owns analysis, resources and packet
admission; this module cannot start an audio process.
"""
from __future__ import annotations

from pathlib import Path
import argparse
import ast
import hashlib
import json
import os
import re
import sys

HERE=Path(__file__).resolve().parent
TEMPLATE_SHA={'run_rebuild.py':'4a9f86d18760b267265acbefd6f3d42f295c39e8662aa29cfb3a905a15ecdd34',
              'finite_search.py':'c785707ff0372b83644563ab3eea9d7928766d136f169504663486980286d7e8',
              'source_effects.py':'3a7f73e7eae120f0c3e5c691d2a5fdcf6b6a0258e66b3ce8332bd1e5d3a16e0a'}
MODS=('registry_projection_v3.py','resume_verified_v3.py','postpremix_lifetime_v3.py','exclusive_stage_meter_v3.py',
      'pair_geometry_v3.py','combined_cue_v3.py','source_preflight_v3.py','effect_reuse_v3.py','verdict_journal_v3.py','learning_summary_v3.py','fresh_lifetime_v3.py')
BASELINE='epochs/completed_source_mix_resume_epoch27_1796046513290233800/finite_search.py'
PINNED_EFFECT_BASELINE='epochs/capacity_rank159_1795688141361832000/source_effects.py'


def sha_bytes(data):return hashlib.sha256(data).hexdigest()
def sha(path):return sha_bytes(Path(path).read_bytes())
def one(src,old,new):
    if src.count(old)!=1:raise ValueError('V3 integration seam changed: '+old[:120])
    return src.replace(old,new)


def one_pattern(src,pattern,new):
    matches=list(re.finditer(pattern,src))
    if len(matches)!=1:raise ValueError('V3 integration pattern changed: '+pattern)
    return one(src,matches[0].group(0),new)


def task_name(template):
    value=Path(template).parent.name
    if not re.fullmatch(r'[A-Za-z0-9_-]+',value):raise ValueError('Unexpected reviewed template task name')
    return value


def transform_runner(src,*,template_task):
    from verdict_journal_v3 import install_as_journal_for_fresh_runtime # verify release API existence at staging, not activate here
    needle="sys.path[:0]=[str(V/'pipeline/transition_pipeline_v2'),str(V/'pipeline/transition_index_v1')]"
    src=one(src,needle,needle+"\nfrom resume_verified_v3 import already_delivered,decision,verify_frozen_overlay\n_done=already_delivered(V)\nif _done is not None:\n print(json.dumps(_done,ensure_ascii=False),flush=True);raise SystemExit(0)\nif decision(V).stage=='ASSEMBLY_ONLY':raise RuntimeError('Verified assembly-only checkpoint requires its original admitted assembly consumer; do not restart source rendering')\nfrom verdict_journal_v3 import install_as_journal_for_fresh_runtime\ninstall_as_journal_for_fresh_runtime()")
    src=one(src,"C=runtime_config();P=rd(V/'REBUILD_PACKET.json');request=rd(V/'BUILD_REQUEST.json')","C=runtime_config();P=rd(V/'REBUILD_PACKET.json');request=rd(V/'BUILD_REQUEST.json');verify_frozen_overlay(V,P)\nfrom fresh_lifetime_v3 import bounded_runtime\nC=bounded_runtime(C)")
    src=one(src,"runtime=rd(P['runtime_path']);workspace=__import__('task_storage').Workspace(configured_workspace(runtime,str(V)))","runtime=bounded_runtime(rd(P['runtime_path']));workspace=__import__('task_storage').Workspace(configured_workspace(runtime,str(V)))")
    src=one(src,"for k in('TEMP','TMP','TMPDIR'):os.environ[k]=str(R/'scratch/transport_tmp')","for k in('TEMP','TMP','TMPDIR'):os.environ[k]=str(V/'transport_tmp')")
    src=one(src,"__import__('shared_head_chapter_hints').install(__import__('source_chapter_bounds'),request['source_order'],30)\n","")
    src=one(src,"  __import__('cold_baseline_inputs').install_and_compact(storage_media)","  __import__('fresh_lifetime_v3').activate_existing(storage_media)")
    src=one(src,"    write('BUILD_REQUEST.json',request)\n\n   for identity,repair", "    write('BUILD_REQUEST.json',request)\n   __import__('shared_head_chapter_hints').install(__import__('source_chapter_bounds'),request['source_order'],0)\n   if request.get('build_kind')=='new_unused_set':__import__('fresh_lifetime_v3').begin_after_plan(V,request['source_order'],storage_media,lease)\n\n   for identity,repair")
    src=one(src," from checked_metadata_memo import CheckedMetadataMemo\n import superdj_rebuild.dispatch as checked_metadata\n metadata_memo=CheckedMetadataMemo()\n stack.enter_context(metadata_memo.installed(checked_metadata))", " from registry_projection_v3 import RegistryProjection\n import superdj_rebuild.dispatch as checked_metadata\n metadata_memo=RegistryProjection()\n stack.enter_context(metadata_memo.installed(checked_metadata))")
    src=one(src,"   write('CHECKED_METADATA_METRICS.json',dict(hits=metadata_memo.hits,misses=metadata_memo.misses))", "   write('CHECKED_METADATA_METRICS.json',dict(metadata_memo.metrics))")
    src=one(src,"   cue_metrics=__import__('combined_cue_prechecks').install(","   cue_metrics=__import__('combined_cue_v3').install(")
    marker="   search=FiniteSearch(index,journal,V,lease=lease,build_id=request['build_id'])"
    src=one(src,marker,marker+"\n   from learning_summary_v3 import digest as catalogue_digest\n   catalogue=dict(variants=search.nodes,sha256=catalogue_digest(search.nodes))\n   if catalogue['sha256']!=P['ladder_sha256']:raise RuntimeError('Frozen ordered V3 catalogue differs from task packet')\n   catpath=V/'V3_LADDER_CATALOGUE.json'\n   if catpath.exists():assert rd(catpath)==catalogue\n   else:write(catpath.name,catalogue)")
    src=one(src,"prefix_seal=__import__('sealed_voice_regions').Seal(V,rd(V/'SEALED_VOICE_REGION_CAPTURE.json'))\nsealed_history=__import__('sealed_source_inputs').History(V,rd(V/'SEALED_SOURCE_INPUT_RETIREMENT.json'),prefix_seal)\nprefix_seal.history=sealed_history\n__import__('sealed_source_inputs').configure(sealed_history)","from resume_verified_v3 import prefix_scope\nprefix_seal,sealed_history=prefix_scope(V)")
    src=one(src," if (V/'COMPLETED_SOURCE_AUDIO_RETIREMENT.json').exists()and not ready_marker.exists():"," if ((V/'COMPLETED_SOURCE_AUDIO_RETIREMENT.json').exists()or(V/'POSTPREMIX_V3_RETIREMENT.json').exists())and not ready_marker.exists():")
    src=one(src,"  load_finishing_checkpoint(rd(ready_marker)['receipt'])","  __import__('resume_verified_v3').verify_premix(V)")
    old="   with prefix_seal.installed(search),readonly_numeric_clock(clocks,native,lease,before_native=validate_readonly_native),signal_memo.installed(measurement_functions):\n    rendered,effective,actual_rows,actual_files=search.run(plan,rows,prepared,work/'premix.wav',work/'render',renderer=render,**controls)"
    new="""   from exclusive_stage_meter_v3 import ExclusiveStageMeter,bindings as timing_bindings
   from source_preflight_v3 import installed as exact_source_preflight
   import attack_feasibility,exact_cue_precheck,readonly_clock_cache,source_invariant_retention,incoming_nominal_ceiling,nominal_beat_prefix
   timings=ExclusiveStageMeter();preflight=None
   try:
    with prefix_seal.installed(search),readonly_numeric_clock(clocks,native,lease,before_native=validate_readonly_native),signal_memo.installed(measurement_functions),exact_source_preflight(V,attack_feasibility,digest_for_path=session.digest,exact_cue=exact_cue_precheck,clock_cache_module=readonly_clock_cache,clock_store=clocks,source_controls_engine=session.objects.engine_for('source_controls'),source_invariant_module=source_invariant_retention,incoming_ceiling_module=incoming_nominal_ceiling,nominal_prefix_module=nominal_beat_prefix) as preflight,timings.install(timing_bindings(search,session,lease)),timings.span('full_ladder'):
     rendered,effective,actual_rows,actual_files=search.run(plan,rows,prepared,work/'premix.wav',work/'render',renderer=render,**controls)
   finally:
    try:write('V3_STAGE_TIMINGS_'+P['implementation_sha256'][:16]+'.json',dict(**timings.snapshot(),source_preflight=preflight.report()if preflight is not None else{},registry_projection=dict(metadata_memo.metrics)))
    except OSError:pass # keep the original service/quality exception"""
    src=one(src,old,new)
    src=one(src," __import__('finishing_phase_lifetime').reserve_finishing(state)",""" if (V/'POSTPREMIX_V3_RETIREMENT.json').is_file():
  __import__('postpremix_lifetime_v3').release_for_finishing(V,state,lease,admission,read_state=__import__('journal').read_state,authorized=request.get('automatic_completed_source_retirement')is True)
 try:__import__('finishing_phase_lifetime').reserve_finishing(state)
 except ServiceBlocked as error:
  if 'explicit own-work bound'not in str(error)or request.get('automatic_completed_source_retirement')is not True:raise
  __import__('postpremix_lifetime_v3').release_for_finishing(V,state,lease,admission,read_state=__import__('journal').read_state,authorized=True)
  __import__('finishing_phase_lifetime').reserve_finishing(state)""")
    src=one(src,f"(R/'reports/{template_task}/RESULT.json')","(R/'reports'/V.parent.name/'RESULT.json')")
    marker=" write('RESULT.json',receipt);journal.build_finished(verified_complete_set=True,final_receipt_sha256=sha(V/'RESULT.json'),seconds=time.time()-started);status('verified_full_rebuild_ready',heavy_active=False)"
    src=one(src,marker,marker+"""\n # Analytics is subordinate to already verified delivery. No new audio and
 # no physical attempt. A separate service diagnostic cannot unpublish it.
 try:
  tick=time.perf_counter();learning=__import__('learning_summary_v3').summarize(V,read_state=__import__('journal').read_state)
  learning['analytics_seconds']=time.perf_counter()-tick
  __import__('task_storage').check(3*len(json.dumps(learning,ensure_ascii=False).encode('utf8'))+65536)
  write('V3_LEARNING_SUMMARY.json',learning)
 except Exception as analytics_error:
  print('Postbuild analytics service failure: '+str(analytics_error),flush=True)
  try:write('V3_ANALYTICS_FAILURE.json',dict(type=type(analytics_error).__name__,reason=str(analytics_error),delivery_still_verified=True))
  except OSError:pass""")
    compile(src,'run_rebuild_v3.py','exec');return src


def transform_analysis(src,*,template_task):
    src=one(src,f"OUT=R/'reports/{template_task}'","OUT=R/'reports'/V.parent.name")
    src=one_pattern(src,r'time\.time\(\)-\d{10}(?:\.\d+)?',"time.time()-rd(OUT/'TASK_START.json')['task_accepted_epoch']")
    src=one(src,'from checked_metadata_memo import CheckedMetadataMemo','from registry_projection_v3 import RegistryProjection')
    src=one(src,'CheckedMetadataMemo().installed(checked)','RegistryProjection().installed(checked)')
    src=one(src,"for k in('TEMP','TMP','TMPDIR'):os.environ[k]=str(R/'scratch/transport_tmp')","for k in('TEMP','TMP','TMPDIR'):os.environ[k]=str(V/'transport_tmp')")
    src=one(src," with execution(None,jobs=1,cpu_jobs=1,devices=cfg.get('gpu_devices',()),", " execution=stack.enter_context(__import__('task_storage').installed_execution())\n with execution(None,jobs=1,cpu_jobs=1,devices=cfg.get('gpu_devices',()),")
    src=one(src,"cfg=runtime_config();packet=rd(V/'ANALYSIS_FAST_PACKET.json');selection=rd(V/'SELECTION_FAST.json')","cfg=runtime_config();packet=rd(V/'ANALYSIS_FAST_PACKET.json');selection=rd(V/'SELECTION_FAST.json')\nfrom resume_verified_v3 import verify_frozen_overlay\nverify_frozen_overlay(V,packet)\nfrom fresh_lifetime_v3 import bounded_runtime\ncfg=bounded_runtime(cfg)")
    compile(src,'analyze_prepare_fast_v3.py','exec');return src


def reviewed_code(template):
    """Only exact actual engine source bytes, never data (dry default)."""
    template=Path(template).resolve(strict=True);packet=json.loads((template/'REBUILD_PACKET.json').read_text('utf8'))
    if not(template/'RESULT.json').is_file():raise ValueError('Template must be reviewed completed code, not a live producer')
    for name,h in TEMPLATE_SHA.items():
        if sha(template/name)!=h:raise ValueError('Unreviewed source template '+name)
    packet_by={str(Path(x['path'])):x['sha256']for x in packet['files']};code={}
    for p in (list(sorted(template.glob('*.py')))+list(sorted((template/'pipeline').glob('*/*.py')))):
        h=packet_by.get(str(p))
        if h is None:continue # unpinned historical maintenance scripts do not become runtime
        raw=p.read_bytes()
        if sha_bytes(raw)!=h:raise ValueError('Pinned source file changed: '+str(p))
        code[str(p.relative_to(template)).replace('\\','/')]=raw
    required={'run_rebuild.py','analyze_prepare_fast.py','finite_search.py','projected_switch_integrity.py','source_effects.py','source_invariant_retention.py'}
    if not required<=code.keys():raise ValueError('Reviewed template packet lacks required run code')
    return code


def compile_release(template,target_hint=None):
    from verdict_journal_v3 import transform_fresh_runtime
    from effect_reuse_v3 import transform_source_effects,bind_invariant_revision
    from pair_geometry_v3 import UPSTREAM_SHA
    template=Path(template).resolve(strict=True);original=reviewed_code(template);out=dict(original)
    target=Path(target_hint).resolve()if target_hint is not None else template.parent.parent/'v3-dry-review-not-a-task'/'engine'
    def src(name):return original[name].decode('utf8')
    finite,projection=transform_fresh_runtime(src('finite_search.py'),src('projected_switch_integrity.py'))
    out['finite_search.py']=finite.encode('utf8');out['projected_switch_integrity.py']=projection.encode('utf8')
    out['source_effects.py']=transform_source_effects(src('source_effects.py')).encode('utf8')
    inv,inv_proof=bind_invariant_revision(src('source_invariant_retention.py'),original['source_effects.py'],out['source_effects.py'],target/'source_effects.py',pinned_effect_bytes=(template/PINNED_EFFECT_BASELINE).read_bytes(),projection_baseline_bytes=original['projected_switch_integrity.py'],installed_projection_bytes=out['projected_switch_integrity.py'],installed_projection_path=target/'projected_switch_integrity.py')
    out['source_invariant_retention.py']=inv.encode('utf8')
    task=task_name(template)
    out['run_rebuild.py']=transform_runner(src('run_rebuild.py'),template_task=task).encode('utf8');out['analyze_prepare_fast.py']=transform_analysis(src('analyze_prepare_fast.py'),template_task=task).encode('utf8')
    out['build_new_plan.py']=one_pattern(src('build_new_plan.py'),r'seed=\d{8}',"seed=int(json.loads((root/'SELECTION.json').read_text('utf8'))['seed'])").encode('utf8')
    baseline=(template/BASELINE).read_bytes();cue=(template/'cue_matrix.py').read_bytes()
    if sha_bytes(cue)!=UPSTREAM_SHA:raise ValueError('CUE arithmetic package changed')
    tree=ast.parse(cue.decode('utf8'));pin=next(ast.literal_eval(n.value)for n in tree.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='FINITE_SHA'for t in n.targets))
    if sha_bytes(baseline)!=pin:raise ValueError('Historical approved finite baseline changed')
    out['pair_geometry_v3_baseline.py']=baseline
    out['pair_geometry_v3_projection_baseline.py']=original['projected_switch_integrity.py']
    for name in MODS:out['pipeline/transition_pipeline_v2/'+name]=(HERE/name).read_bytes()
    # This descriptor binds only the portable catalogue, not the old source
    # order, runtime packet, authorization, consumed ranks or old audio.
    desc=json.loads((template/'REVIEWED_EFFECT_CONTINUATION_20261128.json').read_text('utf8'))
    out['REVIEWED_EFFECT_CONTINUATION_20261128.json']=json.dumps({k:desc[k]for k in('old_catalogue_sha256','new_catalogue_sha256')},sort_keys=True).encode('utf8')
    out['V3_PITCH_PROJECTION_PROOF.json']=json.dumps(inv_proof,sort_keys=True).encode('utf8')
    for name,data in out.items():
        if name.endswith('.py'):compile(data,name,'exec')
    return original,out


def stage(template,target):
    """Write new source-only engine before any new packet is frozen.

    Explicit caller must already have approval for the new task root. This
    function neither grants the lease nor modifies the configured limits.
    """
    from superdj.storage_budget import validate_storage_path
    target=Path(target).resolve(strict=True);template=Path(template).resolve(strict=True)
    if target==template or target.is_relative_to(template)or not target.name=='engine' or list(target.iterdir()):raise ValueError('Need a new EMPTY engine directory')
    validate_storage_path(target)
    for p in(target,*target.parents):
        if getattr(p.lstat(),'st_file_attributes',0)&0x400:raise ValueError('New engine path is a reparse point')
    original,out=compile_release(template,target)
    for name,raw in out.items():
        p=target/name
        if p.resolve()!=p or not p.is_relative_to(target):raise ValueError('Staged source escaped task')
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('xb')as f:f.write(raw);f.flush();os.fsync(f.fileno())
    manifest={n:sha_bytes(x)for n,x in out.items()};path=target/'V3_CODE_READY.json'
    with path.open('x',encoding='utf8')as f:json.dump(dict(source_only=True,manifest=manifest),f,sort_keys=True);f.flush();os.fsync(f.fileno())
    return manifest


def freeze_file_rows(engine,external=(),extras=()):
    """Use in analysis/render packet construction instead of a *.py glob.

    Includes the V3 static descriptors and staging marker in immutable task
    bindings. Exact external shared dependencies and task-specific metadata
    remain caller-supplied; an old packet's audio or authority is never copied.
    """
    from resume_verified_v3 import verify_frozen_overlay
    root=Path(engine).resolve(strict=True);marker=root/'V3_CODE_READY.json';doc=json.loads(marker.read_text('utf8'))
    result={}
    for row in external:
        p=Path(row['path']).resolve(strict=True)
        if sha(p)!=row['sha256']:raise ValueError('Frozen external dependency changed: '+str(p))
        result[str(p)]={'path':str(p),'sha256':row['sha256']}
    for name in (*doc['manifest'],marker.name,*extras):
        q=(root/name).resolve(strict=True)
        if not q.is_relative_to(root):raise ValueError('Task metadata escaped staged engine')
        h=sha(q)
        if name in doc['manifest'] and h!=doc['manifest'][name]:raise ValueError('Staged implementation changed: '+name)
        result[str(q)]={'path':str(q),'sha256':h}
    rows=[result[k]for k in sorted(result)];verify_frozen_overlay(root,{'files':rows})
    return rows,hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('template',type=Path);parser.add_argument('--stage-code',type=Path);args=parser.parse_args()
    if args.stage_code is None:
        old,new=compile_release(args.template);print(json.dumps(dict(dry_compile=True,files=len(new),changed=[n for n,x in new.items()if old.get(n)!=x],new_audio_bytes=0),ensure_ascii=False,indent=2))
    else:print(json.dumps(dict(code_files=len(stage(args.template,args.stage_code)),producer_started=False)))
