"""Exact reuse of an accepted deck when only overlap/other-deck metadata changed.

This repairs temporary index data at an idle attempt boundary. It does not move
audio, waive a quality check, change a clock, or approve a new overlap.
"""
from copy import deepcopy
from pathlib import Path
from datetime import datetime,timezone
import json


def legacy_dependencies(value):
    result=dict(value);row=value.get('record',{})
    if 'render_evidence_timeline_signature'in row:
        result['record']=dict(row);result['record'].pop('render_evidence_timeline_signature')
    return result


def semantic_dependencies(value):
    result=legacy_dependencies(value)
    blend={'mid_handoff_bars','bass_handoff_beats','handoff_windows',
           'whole_spectrum_handoff','mid_energy_mode','difficult_transition'}
    for side,other in (('previous','outgoing'),('next','incoming')):
        edge=value.get(side)
        if (edge and edge.get('mode')=='beatmapped_bass_swap'
                and edge.get('tempo_technique')=='shared_phase_sync'):
            ignored=blend|{other+'_source_start',other+'_source_end',other+'_native_clock',other+'_cue'}
            result[side]={k:v for k,v in edge.items() if k not in ignored}
    return result


def rebind_clip_context(index,old_dependencies,new_dependencies,*,old_key,new_key,proof_path):
    """Bind one exact old result to a legacy key after semantic input proof.

    The caller must be at an idle attempt boundary. Both keys are independently
    recomputed with the retained stage engine. Own section locks, maps, source,
    preparation, shared clocks, processing and unknown fields stay binding.
    """
    from .execution import key_for
    from .storage import write_json
    from .storage_budget import validate_storage_path
    if index.session.persistent:raise ValueError('This repair is for a retained temporary index only')
    if index.session.model_running or index.session.audio_busy:raise RuntimeError('Workers are active')
    proof_path=Path(proof_path).resolve();validate_storage_path(proof_path)
    engine=index._stage_engine('clip')
    key=lambda dependencies:key_for({'engine':engine,'stage':'clip','dependencies':legacy_dependencies(dependencies)})
    if key(old_dependencies)!=old_key or key(new_dependencies)!=new_key:
        raise ValueError('Captured dependencies do not bind the exact recorded index keys')
    signature=key_for(semantic_dependencies(old_dependencies))
    if signature!=key_for(semantic_dependencies(new_dependencies)):
        raise ValueError('The deck processing inputs differ; an index alias cannot replace DSP')
    if old_key==new_key:raise ValueError('The exact context already has the same key')
    with index._budget_guard():
        budget=deepcopy(index._read('budget'))
        decision=index._read(old_key)
        if not decision or decision.get('state')!='accepted' or decision.get('stage')!='clip':
            raise ValueError('No recorded accepted source context')
        if index._read(new_key)is not None or index._memory_result(new_key)is not None:
            raise ValueError('Target context already has its own decision; preserve it')
        value=index._memory_result(old_key)
        if value is None:raise ValueError('Old source artifacts are missing or corrupt')
        if value.get('previous_transition') or value.get('next_transition'):
            raise ValueError('The old deck carries transition updates requiring a separate review')
        proof={'schema':'superdj-exact-clip-context-rebind-v1','applied':False,
            'created':datetime.now(timezone.utc).isoformat(),'old_key':old_key,'new_key':new_key,
            'stage_engine':engine,'semantic_input_sha256':signature,
            'budget_before':budget,'own_source_grid_and_pcm_processing_unchanged':True,
            'old_artifacts_independently_hashed':True,'audio_recomputed':False,
            'audio_copied_or_moved':False,'actual_overlap_and_final_checks_still_required':True}
        index.session.work_budget.check(additional=3*(len(json.dumps(value).encode())+len(json.dumps(proof).encode()))+8192)
        write_json(proof_path,proof)
        try:
            index._remember(new_key,value)
            index._write(new_key,deepcopy(decision))
            if index._read('budget')!=budget:raise RuntimeError('Render budget changed during metadata repair')
            proof['applied']=True;write_json(proof_path,proof)
        except BaseException:
            with index.lock:
                if new_key in index.results:index.result_bytes-=index.results.pop(new_key)['bytes']
                if new_key in index.memory:
                    index.memory_bytes-=index.memory_sizes.pop(new_key);del index.memory[new_key]
            if index.temporary_root is not None:
                for kind in ('result','accepted'):index._temporary_path(kind,new_key).unlink(missing_ok=True)
            raise
        index.session.count('clip_context_metadata_rebinds')
        return proof
