"""Bind native refusals to their real source, and terminal proofs to current inputs."""
from copy import deepcopy
from superdj.execution import key_for

MIX_ONLY=('mid_energy_mode','mid_handoff_bars','bass_handoff_beats','handoff_windows','whole_spectrum_handoff','difficult_transition','finite_variant_id','finite_terminal_journal_sha256','native_switch_authority_sha256')
def edge_clock(edge):
 if edge is None:return None
 return {k:v for k,v in edge.items()if k not in MIX_ONLY}
def section_input(section,excluded=()):
 return {k:v for k,v in section.items()if k not in excluded and not k.startswith('predicted_')and k not in('source_span_seconds','selection','native_clock_calibration')}
def terminal_key(plan,rows,files,pair,controls,digest):
 at=plan['order'].index(pair[0]);edges=plan['edges']
 return key_for(dict(**__import__('source_chapter_bounds').selector_binding(pair),records=[r for r in rows if r['id']in pair],prepared={k:files[k]for k in pair},stream_sha256={i:{k:digest(files[i][k])for k in('path','vocal_path','drum_path')}for i in pair},sections={k:section_input(plan['sections'][k])for k in pair},previous=edge_clock(edges[at-1]if at else None),following=edge_clock(edges[at+1]if at+1<len(edges)else None),controls={k:v for k,v in controls.items()if not callable(v)}))

def modifies_source(node,pair,identity,prepared):
 action=node['method'];side=pair.index(identity)
 if side==1 and node.get('semitones'):
  assigned=(prepared.get('provenance')or{}).get('pitch_adjustment')or{}
  if assigned.get('semitones')!=node['semitones']:return True
 return action=='loop_both'or(side==0 and action in('loop_out','loop_rhythm_bed'))or(side==1 and action in('loop_in','loop_melodic_bed','riff_support'))

def native_source_key(plan,rows,files,pair,identity,role,bars,controls,digest):
 # Source-clock calibration explicitly retains the shared output clock. Other
 # deck pitch/PCM cannot change an unchanged source's native observation bound.
 if role not in('head','tail')or identity!=pair[0 if role=='tail'else 1]or not bars:return None
 by={r['id']:r for r in rows};record=by[identity];prepared=files[identity]
 if not isinstance(prepared,dict)or any(not prepared.get(k)for k in('path','vocal_path','drum_path')):return None
 at=plan['order'].index(identity);edges=plan['edges'];opposite=edges[at-1]if role=='tail'and at else edges[at]if role=='head'and at<len(edges)else None
 evidence=deepcopy(record.get('kick_evidence')or{})
 for view in evidence.values():
  if isinstance(view,dict)and view.get('path'):view['content_sha256']=digest(view['path'])
 timing={k:record.get(k)for k in('id','bpm','duration','duration_seconds','beats','downbeats','grid','protected_ranges','playback_intent','rubberband_engine_override','rubberband_profile_override','loudness_lufs')}
 timing['kick_evidence']=evidence;timing['drum_source_start_seconds']=(record.get('vocal_stem')or{}).get('drum_source_start_seconds',0.)
 bpms={r['id']:r['bpm']for r in rows}
 other_clock=edge_clock(opposite)
 if other_clock:other_clock={**other_clock,'source_bpms':[bpms[opposite['from']],bpms[opposite['to']]]}
 if role=='tail'and opposite and opposite.get('transition_policy')=='native_switch'and opposite.get('finite_terminal_switch'):
  from renderer_factory import cut_authority
  # Fresh current authorization is still checked. Only this source's own
  # native one-bar reset can affect its local timing map; the other deck's
  # endpoint and the permission-document hash cannot change that map.
  locks=opposite.get('cue_locks')or{}
  own_field='incoming_start_seconds'if role=='tail'else'outgoing_end_seconds'
  own_section='start'if role=='tail'else'end'
  if locks.get(own_field)==plan['sections'][identity][own_section]and opposite.get('native_switch_authority_sha256')==cut_authority(opposite['from'],opposite['to'],opposite):
   other_clock=dict(exact_native_reset_source_clock=True,source_id=identity,source_boundary=locks[own_field],native_bpm=record['bpm'],reset_window_bars=1,shared_overlap_frames=0)
 return key_for(dict(source=timing,streams={k:digest(prepared[k])for k in('path','vocal_path','drum_path')},opposite_section=section_input(plan['sections'][identity],('end'if role=='tail'else'start',)),opposite_clock=other_clock,shared_clock=dict(beats=4*bars,bpms=[bpms[k]for k in pair],selector='bar'if bars==1 else'native_beats'),controls={k:v for k,v in controls.items()if not callable(v)}))


def native_preference_key(plan,rows,files,pair,identity,role,bars,controls,digest):
 # Ranking advice only. A new CUE recomputes its local confidence; that changing
 # label must not make an unchanged source forget which previous CUE failed.
 # The opposite boundary/evidence, waveform, clock, BPMs and controls still bind.
 # exact_cue_precheck never consumes this key as an ineligibility proof.
 p={**plan,'sections':{**plan['sections'],identity:dict(plan['sections'][identity])}}
 p['sections'][identity].pop(role+'_local_evidence',None)
 return native_source_key(p,rows,files,pair,identity,role,bars,controls,digest)
