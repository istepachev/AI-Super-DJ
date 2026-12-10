"""Retain verified canonical source references without moving musical anchors."""
from __future__ import annotations

from copy import deepcopy
from collections import OrderedDict
from pathlib import Path
import hashlib
import json
import os
import tempfile
import threading
import time

import numpy as np
import soundfile as sf

from .native_onset_grid import (SCHEMA,CONFIRMED,CLOCK_TOLERANCE_SECONDS,REFERENCE_BAND,REFERENCE_MIN_CORRELATION,
    REFERENCE_MIN_MARGIN,UnconfirmedGrid,causal_reference_band,reference_templates,match_reference_templates,
    decode_native_source,evidence_binding,window_binding)


def bound_native_windows(evidence,warp,sample_rate):
    """Only a complete unchanged set of active source windows is eligible."""
    mappings={k:v for k,v in warp.get('input_output_beat_mapping',{}).items() if v and
        any(a.get('role')==k+'_sync_control' for a in warp.get('anchors',[]))}
    if not mappings:return None
    found=[]
    for role,points in mappings.items():
        candidate=((evidence or {}).get(role) or {}).get('confirmed_native_onset_grid')
        if not candidate:return None
        grid=candidate.get('evidence') or {}
        try:
            if (grid.get('schema')!=SCHEMA or grid.get('status')!=CONFIRMED or not grid.get('auto_applied') or
                grid.get('binding_sha256')!=evidence_binding(grid) or candidate.get('binding_sha256')!=grid['binding_sha256'] or
                candidate.get('source_sha256')!=grid['source_sha256']):return None
            if any(p.get('beat')!=i for i,p in enumerate(points)):return None
            window=window_binding(grid,[p['source_seconds'] for p in points],sample_rate)
            if window is None:return None
            found.append((role,candidate,window))
        except (ValueError,TypeError,KeyError,OverflowError):return None
    first=found[0][1]
    if any(c['binding_sha256']!=first['binding_sha256'] or c['source_path']!=first['source_path'] or c.get('decoder_executable')!=first.get('decoder_executable') for _,c,_ in found):return None
    return {**first,'legacy_sources':{role:{k:v for k,v in ((evidence or {}).get(role) or {}).items() if k!='confirmed_native_onset_grid'}
        for role,_,_ in found}},{role:window for role,_,window in found}


def legacy_evidence(evidence):
    """Remove only the new marker, preserving prior explicit/estimate options."""
    if not evidence:return evidence
    out={}
    for role,source in evidence.items():
        if not isinstance(source,dict):out[role]=source;continue
        record={k:v for k,v in source.items() if k!='confirmed_native_onset_grid'}
        if record:out[role]=record
    return out or None


def _visible(row,margin=REFERENCE_MIN_MARGIN):
    return bool(row and row.get('eligible') and row.get('template_correlation',0.)>=REFERENCE_MIN_CORRELATION and row.get('alternative_peak_margin',0.)>=margin)


def _view(row,centre):
    return {'native_unique':_visible(row),'correlation':row.get('template_correlation') if row else None,
            'alternative_peak_margin':row.get('alternative_peak_margin') if row else None,
            'delay_seconds':float(row['time']-centre) if row and row.get('time') is not None else None}


def source_observations(grid,first,last):
    """Retain every source observation but never invent an attack at a grid."""
    rows=[];sr=grid['source_sample_rate'];samples=grid['corrected_beat_samples'];active=grid.get('reviewed_anchor_times_seconds') or [s/sr for s in samples]
    observations=grid['observations']
    for i in range(first+1,last):
        r=observations[i]
        if r['beat_index']!=i or r['grid_sample']!=samples[i]:raise ValueError('Bound native event ordinal changed')
        sample=r.get('raw_front_sample')
        rows.append({'relative_beat':i-first,'absolute_source_beat_index':i,'nominal_source_seconds':active[i],
            'known_source_primary':bool(r.get('source_primary_observed') and sample is not None),'original_raw_candidate_sample':sample,
            'source_observation':deepcopy(r)})
    return rows


def decide_native_references(rows,role):
    """Source-only physical decisions; a known timing contradiction stops."""
    from .timing_safety import SourceWindowFailure
    result=[];unknown=[];contradictions=[]
    for r in rows:
        v=r.get('tested_visibility')
        if not r['known_source_primary'] or not v:
            unknown.append({**r,'reason':'source primary unresolved; quarter remains inferred'});continue
        raw=v['original_source_seconds'];nominal=r['nominal_source_seconds'];own=v['original_canonical'];prep=v['prepared_canonical']
        if own['native_unique'] and abs(raw-nominal+(own['delay_seconds'] or 0.))>CLOCK_TOLERANCE_SECONDS:
            contradictions.append({**r,'reason':'recognized original primary front lies outside unchanged approved clock tolerance'});continue
        if not own['native_unique'] or not prep['native_unique']:
            unknown.append({**r,'reason':'original/prepared canonical reference not uniquely recognizable'});continue
        if abs(own['delay_seconds'])>CLOCK_TOLERANCE_SECONDS or abs(prep['delay_seconds'])>CLOCK_TOLERANCE_SECONDS or abs(v['prepared_absolute_seconds']-nominal)>CLOCK_TOLERANCE_SECONDS:
            contradictions.append({**r,'reason':'recognized exact prepared primary contradicts native/approved source timing'});continue
        # Legacy and low-body views are never a replacement for the canonical
        # event; independently visible contrary evidence cannot be hidden.
        for label in ('legacy','bass'):
            a,b=v[f'original_{label}'],v[f'prepared_{label}']
            if a['native_unique'] and b['native_unique'] and (abs(a['delay_seconds'])>CLOCK_TOLERANCE_SECONDS or abs(b['delay_seconds'])>CLOCK_TOLERANCE_SECONDS):
                contradictions.append({**r,'reason':f'independently visible {label} native reference contradicts canonical original/prepared timing'});break
        else:result.append(r)
    if contradictions:
        raise SourceWindowFailure('Recognized source primary/body contradicts confirmed native timing; choose another source window',role=role,
            evidence={'native_contradictions':contradictions,'unverified_source_observations':unknown,
                      'source_anchors_edited':False,'timing_gate_relaxed':False,'stretch_not_started':True})
    if len(result)<8:
        raise SourceWindowFailure('Confirmed source lattice has insufficient independently visible original/prepared kick fronts in this window',role=role,
            evidence={'recognized_count':len(result),'unverified_source_observations':unknown,'required_history_clock_tolerance':CLOCK_TOLERANCE_SECONDS,
                      'source_anchors_edited':False,'timing_gate_relaxed':False})
    return result,unknown


def _templates(signal,centres):
    # Existing zero-phase stock same-event and bass reference shapes.
    return reference_templates(signal,centres,kind='full')


def _read_legacy(audio,rate,band,centres,templates):
    from .kick_grid import template_attack_rows
    if not len(templates):return []
    return template_attack_rows(audio,rate,centres,templates,minimum_correlation=REFERENCE_MIN_CORRELATION,attack_band_hz=band)


def _recover_source_families(original,sr,grid,observations,causal,bass,rows):
    """Finite same-source recognition behind a competing raw peak.

    Train only from already observed causal fronts in independent training
    time zones. A repeated waveform is not a quarter merely by occurring in
    its vicinity: require unique front identity, an independent low-body
    reference (or a second visible bright front plus known low pulse), and
    the unchanged 3ms quarter tolerance. Do not refit the lattice.
    """
    known=[o for o in observations if o['beat_index'] in rows and not o.get('holdout') and o.get('source_primary_within_3ms')
           and abs(o.get('raw_front_offset_seconds') or 0.)<=.0015 and rows[o['beat_index']]['canonical']['native_unique']]
    if len(known)<12:return [],{'executed':False,'reason':'insufficient known source training references'}
    bright_band=(650,3600);bright_signal=causal_reference_band(original,sr,bright_band)
    groups={}
    for o in known:groups.setdefault(o['beat_index']//16,[]).append(o)
    refs=[max(g,key=lambda o:(o.get('bright_support',False),-abs(o.get('raw_front_offset_seconds') or 0.))) for _,g in sorted(groups.items())]
    if len(refs)>12:refs=[refs[round(i*(len(refs)-1)/11)] for i in range(12)]
    def view_set(ref,targets,times):
        pos=rows[ref['beat_index']]['array_index'];rtime=rows[ref['beat_index']]['source_seconds']
        high,good=reference_templates(bright_signal,[rtime],'full')
        if good!=[0]:return []
        n=len(times)
        repeat=lambda x:np.repeat(x[None,:],n,axis=0)
        main=match_reference_templates(original,sr,times,repeat(causal[pos]),minimum_margin=.05)
        bright=match_reference_templates(original,sr,times,repeat(high[0]),band=bright_band,minimum_margin=.02)
        low=_read_legacy(original,sr,(35,180),times,repeat(bass[pos]))
        results=[]
        for o,t,a,b,c in zip(targets,times,main,bright,low):
            delta=a['time']-t;front=_visible(a,margin=.05)
            bright_ok=_visible(b) and abs(b['time']-a['time'])<=CLOCK_TOLERANCE_SECONDS
            low_ok=_visible(c) and abs(c['time']-a['time'])<=CLOCK_TOLERANCE_SECONDS
            low_conflict=_visible(c,margin=.05) and abs(c['time']-a['time'])>CLOCK_TOLERANCE_SECONDS
            accepted=bool(front and not low_conflict and (low_ok or (o.get('low_eligible') and bright_ok)))
            results.append({'index':o['beat_index'],'observed_seconds':float(a['time']),'delay_seconds':float(delta),
                'canonical':_view(a,t),'bright':_view(b,t),'bass':_view(c,t),'independent_low_reference':bool(low_ok),
                'second_front_and_known_low_pulse':bool(bright_ok and o.get('low_eligible')),'supported':accepted,
                'reference_index':ref['beat_index']})
        return results
    training_times=[rows[o['beat_index']]['source_seconds'] for o in known];families=[]
    for ref in refs:
        tested=view_set(ref,known,training_times)
        good={m['index'] for m in tested if m['supported'] and abs(m['delay_seconds'])<=CLOCK_TOLERANCE_SECONDS and m['index']!=ref['beat_index']}
        if len(good)>=8 and len({i//16 for i in good})>=3:families.append((ref,good))
    selected=[];covered=set()
    for ref,good in sorted(families,key=lambda x:-len(x[1])):
        if selected and len(good-covered)<5:continue
        selected.append((ref,good));covered.update(good)
        if len(selected)>=4:break
    unknown=[o for o in grid['observations'] if not o.get('source_primary_observed')]
    if not selected or not unknown:return [],{'executed':bool(selected),'training_references':[r['beat_index'] for r,_ in selected],
        'recovered':0,'unresolved':[],'reason':'no additional independent same-source family or unknown events'}
    targets=[o['grid_sample']/sr for o in unknown];by={o['beat_index']:[] for o in unknown}
    for ref,_ in selected:
        for m in view_set(ref,unknown,targets):
            if m['supported']:by[m['index']].append(m)
    recovered=[];unresolved=[]
    for o,t in zip(unknown,targets):
        matches=by[o['beat_index']];on=[m for m in matches if abs(m['delay_seconds'])<=CLOCK_TOLERANCE_SECONDS]
        # A known competing same-source transient is not a primary candidate
        # merely because another family found a comfortable quarter.
        if not on or len(matches)>1 and max(m['observed_seconds'] for m in matches)-min(m['observed_seconds'] for m in matches)>CLOCK_TOLERANCE_SECONDS:
            if matches:unresolved.append({'beat_index':o['beat_index'],'matches':matches,'reason':'same-source figure phase or multiple identities ambiguous'})
            continue
        best=max(on,key=lambda m:(m['independent_low_reference'],m['canonical']['correlation']))
        recovered.append({'observation':o,'source_sample':round(best['observed_seconds']*sr),'evidence':best})
    return recovered,{'executed':True,'training_references':[r['beat_index'] for r,_ in selected],
        'training_reference_support':{r['beat_index']:sorted(g) for r,g in selected},'recovered':len(recovered),'unresolved':unresolved,
        'source_timing_tolerance_seconds':CLOCK_TOLERANCE_SECONDS,'no_lattice_refit':True,'minimum_primary_correlation':.90,'minimum_primary_unique_margin':.05}


def _build_source_bank(source,ffmpeg,grid):
    """One original-source decode; retain only verified compact templates."""
    from .kick_grid import attack_band
    from .derived_audio import derived_scope
    from .execution import sha256
    from .native_body_timing import retain_original_bodies
    sr=grid['source_sample_rate'];source=Path(source);before=source.stat()
    try:original=decode_native_source(source,ffmpeg,sample_rate=sr,expected_frames=grid['source_frames'])
    except UnconfirmedGrid as exc:raise RuntimeError('Could not restore confirmed original source PCM: '+str(exc)) from exc
    after=source.stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns) or sha256(source)!=grid['source_sha256']:
        raise ValueError('Original source changed while constructing exact native template bank')
    if not np.isfinite(original).all():raise ValueError('Nonfinite original native waveform')
    observations=[o for o in grid['observations'] if o.get('source_primary_observed') and o.get('raw_front_sample') is not None]
    centres=[o['raw_front_sample']/sr for o in observations]
    with derived_scope():
        canonical_signal=causal_reference_band(original,sr);legacy_signal=attack_band(original,sr,REFERENCE_BAND);bass_signal=attack_band(original,sr,(35,180))
        late_bodies = retain_original_bodies(bass_signal, observations, sr)
        canonical,g=reference_templates(canonical_signal,centres,'full')
        legacy,g2=_templates(legacy_signal,centres);bass,g3=_templates(bass_signal,centres)
        if g!=g2 or g!=g3:raise ValueError('Original canonical/legacy/bass contexts differ')
        times=[centres[i] for i in g];c0=match_reference_templates(original,sr,times,canonical)
        l0=_read_legacy(original,sr,REFERENCE_BAND,times,legacy);b0=_read_legacy(original,sr,(35,180),times,bass)
        rows={}
        for pos,i in enumerate(g):
            o=observations[i];t=centres[i];rows[o['beat_index']]={'array_index':pos,'source_sample':o['raw_front_sample'],'source_seconds':t,
                'reference_kind':'causal_raw_primary','canonical':_view(c0[pos],t),'legacy':_view(l0[pos],t),'bass':_view(b0[pos],t)}
        recovered,supplement=_recover_source_families(original,sr,grid,observations,canonical,bass,rows)
        if recovered:
            rc=[r['source_sample']/sr for r in recovered]
            a,ag=reference_templates(canonical_signal,rc,'full');b,bg=_templates(legacy_signal,rc);c,cg=_templates(bass_signal,rc)
            if ag!=bg or ag!=cg:raise ValueError('Supplemental source waveform context differs')
            rt=[rc[i] for i in ag];av=match_reference_templates(original,sr,rt,a);bv=_read_legacy(original,sr,REFERENCE_BAND,rt,b);cv=_read_legacy(original,sr,(35,180),rt,c)
            keep=[]
            for pos,i in enumerate(ag):
                r=recovered[i];t=rc[i]
                if not _visible(av[pos]) or abs(av[pos]['time']-t)>CLOCK_TOLERANCE_SECONDS:
                    supplement.setdefault('unresolved',[]).append({'beat_index':r['observation']['beat_index'],'reason':'retained supplemental native template itself ambiguous','same_source_evidence':r['evidence']});continue
                k=r['observation']['beat_index'];rows[k]={'array_index':len(canonical)+len(keep),'source_sample':r['source_sample'],'source_seconds':t,
                    'reference_kind':'independent_repeated_same_source_kick_template','same_source_recovery':r['evidence'],
                    'canonical':_view(av[pos],t),'legacy':_view(bv[pos],t),'bass':_view(cv[pos],t)};keep.append(pos)
            if keep:
                canonical=np.concatenate((canonical,a[keep]),axis=0);legacy=np.concatenate((legacy,b[keep]),axis=0);bass=np.concatenate((bass,c[keep]),axis=0)
            supplement['retained_verified_recovered_count']=len(keep)
    for a in (canonical,legacy,bass):a.flags.writeable=False
    # No decoded source waveform or band filter buffer survives; only compact
    # per-event arrays and exact native self-visibility evidence are retained.
    size=sum(a.nbytes for a in (canonical,legacy,bass))+sum(template.nbytes for _,template in late_bodies.values())
    size+=len(json.dumps({'rows':rows,'supplement':supplement},sort_keys=True).encode())
    return {'source_sha256':grid['source_sha256'],'binding_sha256':grid['binding_sha256'],'canonical':canonical,'legacy':legacy,'bass':bass,'rows':rows,'supplement':supplement,'late_bodies':late_bodies,'bytes':size}


def source_reference_bank(source,ffmpeg,grid,session=None):
    """Bounded run-owned exact source bank; no persistent raw or audio cache."""
    from .resources import memory_policy
    key=(grid['source_sha256'],grid['binding_sha256'],hashlib.sha256(json.dumps(grid.get('decoder_identity'),sort_keys=True).encode()).hexdigest())
    if session is None:return _build_source_bank(source,ffmpeg,grid)
    cap=min(64*1024**2,max(0,int(memory_policy()['buffer_budget_bytes'])//16))
    with session.lock:
        state=session.memo.setdefault(('native_onset_reference_bank_v3',),{'entries':OrderedDict(),'locks':{},'bytes':0})
        lock=state['locks'].setdefault(key,threading.Lock())
    with lock:
        with session.lock:
            if key in state['entries']:
                bank=state['entries'][key];state['entries'].move_to_end(key);session.count('native_onset_source_reference_bank_hits');return bank
        started=time.perf_counter();bank=_build_source_bank(source,ffmpeg,grid)
        session.count('native_onset_source_reference_bank_builds')
        if hasattr(session,'timed'):session.timed('native_onset_source_reference_bank_build_seconds',time.perf_counter()-started)
        if bank['bytes']<=cap:
            with session.lock:
                while state['entries'] and state['bytes']+bank['bytes']>cap:
                    _,old=state['entries'].popitem(last=False);state['bytes']-=old['bytes']
                state['entries'][key]=bank;state['bytes']+=bank['bytes']
        return bank


def _save(path,values):
    from .storage_budget import validate_storage_path
    from .execution import current
    array=np.ascontiguousarray(values,dtype='float32');h=hashlib.sha256(array.tobytes()).hexdigest()
    path=Path(path);path=path.with_name(path.stem+'-'+h[:16]+path.suffix);validate_storage_path(path)
    def checked_existing():
        if path.resolve()!=path.absolute():raise ValueError('Canonical native template path redirected')
        with np.load(path,allow_pickle=False) as archive:
            if archive.files!=['templates'] or archive['templates'].dtype!=array.dtype or not np.array_equal(archive['templates'],array):
                raise ValueError('Existing content-addressed native reference differs from exact requested array')
    if path.exists():checked_existing();return str(path)
    session=current()
    if session:session.work_budget.check(additional=array.nbytes+4096)
    fd,tmp=tempfile.mkstemp(prefix='p-',suffix='.tmp',dir=path.parent);temporary=Path(tmp)
    try:
        with os.fdopen(fd,'wb') as stream:np.savez_compressed(stream,templates=array);stream.flush();os.fsync(stream.fileno())
        try:os.link(temporary,path)
        except FileExistsError:checked_existing()
        checked_existing()
    finally:temporary.unlink(missing_ok=True)
    if session:session.check_storage()
    return str(path)


def refine_confirmed_native_grid(path,warp,sample_rate,bound):
    """Use actual original/prepared front identity; leave source and grid fixed."""
    from .timing_safety import initialize_rate_reference,audit_warp_rates,SourceWindowFailure
    from .derived_audio import derived_scope
    from .kick_grid import attack_band
    from .storage_budget import validate_storage_path
    from .audio import ffmpeg_executable
    from .execution import current,sha256,identity
    from .resources import memory_policy
    from .native_body_timing import retain_prepared_bodies
    started=time.perf_counter();candidate,bindings=bound;grid=candidate['evidence'];sr=int(grid['source_sample_rate'])
    clip_path=Path(path).resolve(strict=True);validate_storage_path(clip_path)
    source=Path(candidate['source_path']).resolve(strict=True);actual=sha256(source)
    if actual!=grid['source_sha256']:raise ValueError('Confirmed original native source digest changed')
    ffmpeg=ffmpeg_executable(candidate.get('decoder_executable'));wanted=grid.get('decoder_identity')
    if wanted is not None and wanted!=identity(ffmpeg):raise ValueError('Confirmed native decoder identity changed; reanalysis required')
    info=sf.info(clip_path);trim=warp['trim_start_seconds'];end=warp['trim_end_seconds']
    if info.samplerate!=sample_rate or info.channels!=2 or abs(info.frames-(end-trim)*sample_rate)>1.01:
        raise ValueError('Exact prepared mixture trim/sample identity differs')
    bank=source_reference_bank(source,ffmpeg,grid,current())
    # Original PCM is already released by the compact bank builder, never
    # reserve the complete source again on a cache-hit or prepared-only step.
    if info.frames*8*4+bank['bytes']+128*1024**2>memory_policy()['buffer_budget_bytes']:
        raise MemoryError('Confirmed prepared native reference buffer not admitted')
    with sf.SoundFile(clip_path) as f:prepared=f.read(dtype='float32',always_2d=True)
    if not np.isfinite(prepared).all():raise ValueError('Nonfinite exact prepared native waveform')
    original_anchors=deepcopy(warp['anchors']);original_mapping=deepcopy(warp['input_output_beat_mapping'])
    initialize_rate_reference(warp,sample_rate);prepared_sha=current().digest(clip_path) if current() else sha256(clip_path)
    reports={}
    with derived_scope():
        # Every transform is computed once per exact source/clip in this scope.
        prep_causal=causal_reference_band(prepared,sample_rate)
        prep_legacy=attack_band(prepared,sample_rate,REFERENCE_BAND);prep_bass=attack_band(prepared,sample_rate,(35,180))
        for role,(first,last) in bindings.items():
            planned=source_observations(grid,first,last)
            for r in planned:
                witness=bank['rows'].get(r['absolute_source_beat_index'])
                if witness and witness['reference_kind']=='independent_repeated_same_source_kick_template' and not r['known_source_primary']:
                    # Preserve the old ambiguous raw candidate separately. The
                    # newly recognized same-source event has its own sample.
                    r['known_source_primary']=True;r['supplemental_source_reference_sample']=witness['source_sample']
                    r['same_source_recovery']=witness['same_source_recovery']
                if witness:r['original_source_reference_sample']=witness['source_sample'];r['original_source_reference_kind']=witness['reference_kind']
            known=[r for r in planned if r['known_source_primary'] and r['absolute_source_beat_index'] in bank['rows']]
            witnesses=[bank['rows'][r['absolute_source_beat_index']] for r in known]
            if any(w['reference_kind']=='causal_raw_primary' and w['source_sample']!=r['original_raw_candidate_sample'] for r,w in zip(known,witnesses)):
                raise ValueError('Exact compact source-bank raw sample binding changed')
            target_times=[w['source_seconds']-trim for w in witnesses];indices=np.asarray([w['array_index'] for w in witnesses],dtype=int)
            causal=bank['canonical'][indices];legacy=bank['legacy'][indices];bass=bank['bass'][indices]
            c1=match_reference_templates(prepared,sample_rate,target_times,causal)
            l1=_read_legacy(prepared,sample_rate,REFERENCE_BAND,target_times,legacy);b1=_read_legacy(prepared,sample_rate,(35,180),target_times,bass)
            for n,row in enumerate(known):
                w=witnesses[n];raw=w['source_seconds'];rel=target_times[n];p=c1[n];frame=round(p['time']*sample_rate)
                row['tested_visibility']={'original_source_seconds':raw,'prepared_clip_native_sample':frame,
                    'prepared_absolute_seconds':trim+frame/sample_rate,'original_canonical':w['canonical'],'prepared_canonical':_view(p,rel),
                    'original_legacy':w['legacy'],'prepared_legacy':_view(l1[n],rel),'original_bass':w['bass'],'prepared_bass':_view(b1[n],rel)}
            selected,unknown=decide_native_references(planned,role)
            retained_times=[r['tested_visibility']['prepared_absolute_seconds']-trim for r in selected]
            canon,cgood=reference_templates(prep_causal,retained_times,'full');short,sgood=reference_templates(prep_causal,retained_times,'initial')
            legacy,lgood=_templates(prep_legacy,retained_times);bass,bgood=_templates(prep_bass,retained_times)
            if any(g!=list(range(len(selected))) for g in (cgood,sgood,lgood,bgood)):
                raise SourceWindowFailure('Retained exact prepared canonical source reference lacks context',role=role)
            # Exact self visibility of full canonical template is required;
            # stock reference retention separately selects native short/bass
            # requirements before seeing any output.
            check=match_reference_templates(prepared,sample_rate,retained_times,canon)
            failures=[{'beat':r['relative_beat'],'visibility':_view(v,t)} for r,v,t in zip(selected,check,retained_times) if not _visible(v) or abs(v['time']-t)>CLOCK_TOLERANCE_SECONDS]
            if failures:raise SourceWindowFailure('Exact prepared canonical primary is not uniquely observable',role=role,evidence={'invalid':failures,'timing_gate_relaxed':False})
            mapping=warp['input_output_beat_mapping'][role];events=[];native_figures=[]
            for r in selected:
                beat=r['relative_beat'];p=mapping[beat];v=r['tested_visibility'];absolute=v['prepared_absolute_seconds']
                events.append({'beat':beat,'source_seconds':absolute,'nominal_source_seconds':p['source_seconds'],'output_seconds':p['output_seconds'],
                    'offset_seconds':absolute-p['source_seconds'],'absolute_source_beat_index':r['absolute_source_beat_index'],
                    'original_native_source_sample':r['original_source_reference_sample'],'prepared_clip_native_sample':v['prepared_clip_native_sample'],
                    'source_template_correlation':v['prepared_canonical']['correlation'],'source_template_margin':v['prepared_canonical']['alternative_peak_margin'],
                    'recognition':r['original_source_reference_kind'],'original_and_prepared_visibility':v,
                    **({'same_source_recovery':r['same_source_recovery']} if r.get('same_source_recovery') else {})})
            for r in planned:
                obs=r['source_observation'];off=obs.get('raw_front_offset_seconds');sample=obs.get('raw_front_sample')
                if sample is not None and off is not None and not obs.get('source_primary_observed') and abs(off)>CLOCK_TOLERANCE_SECONDS:
                    native_figures.append({'beat':r['relative_beat'],'absolute_source_beat_index':r['absolute_source_beat_index'],'source_seconds':sample/sr,
                        'classification':'unresolved native transient; quarter assignment unsupported; original figure timing retained','source_observation':obs})
            report={'method':'confirmed causal source quarter clock; same-event exact original/prepared waveform references',
                'evidence':'original mixture','detected':len(planned),'supported':len(events),'unsupported':len(planned)-len(events),'events':events,
                'attack_band_hz':list(REFERENCE_BAND),'attack_kind':'percussive_onset','stable_native_primary_clock':True,
                'control_policy':'source musical quarter anchors frozen; actual event references remain independent of grid',
                'native_rhythm_observations':native_figures,'unverified_native_bass_candidates':[],
                'unverified_confirmed_grid_source_observations':unknown,'source_grid_observations':planned,
                'coarse_grid_inference_repairs':[],'coarse_grid_consensus_recoveries':[],'inferred_grid_points':len(planned)-len(events),
                'low_frequency_gap_recovery':{'executed':False,'recovered_source_events':0,'recovered_beats':[],
                    'reason':'no estimated bass-only primary injection; canonical raw original source events only'},
                'same_source_template_recovered_primary_beats':[e['beat'] for e in events if e['recognition']=='independent_repeated_same_source_kick_template'],
                'same_source_template_family_recovery':{**{k:v for k,v in bank['supplement'].items() if k!='unresolved'},
                    'unresolved':[r for r in bank['supplement'].get('unresolved',[]) if first<r['beat_index']<last]},
                'attack_front_comparison':{'matched_source_events':len(events),'upper_front_selected':True,
                    'body_minus_upper_median_seconds':grid['clock_evidence']['low_peak_minus_upper_phase_seconds'],
                    'source_raw_causal_anchor':True},
                'canonical_reference_kind':SCHEMA,'canonical_reference_convention':grid['reference_convention'],
                'confirmed_native_onset_grid':{'binding_sha256':grid['binding_sha256'],'source_beat_indices':[first,last],
                    'source_sha256':grid['source_sha256'],'prepared_pcm_sha256':prepared_sha}}
            stem=clip_path.stem
            report['attack_templates_path']=_save(clip_path.with_name(stem+f'-{role}-confirmed-legacy.npz'),legacy)
            report['bass_attack_templates_path']=_save(clip_path.with_name(stem+f'-{role}-confirmed-bass.npz'),bass)
            report['canonical_front_attack_templates_path']=_save(clip_path.with_name(stem+f'-{role}-canonical-front.npz'),canon)
            report['canonical_initial_front_attack_templates_path']=_save(clip_path.with_name(stem+f'-{role}-canonical-initial.npz'),short)
            bodies,body_templates=retain_prepared_bodies(prep_bass,warp,events,bank.get('late_bodies',{}),sr,sample_rate)
            if bodies:
                body_path=clip_path.with_name(stem+f'-{role}-native-body-landmarks.npz')
                report['native_body_landmarks']={'events':bodies,
                    'native_body_landmark_templates_path':_save(body_path,body_templates)}
            from .native_onset_estimate_witness import retain_estimated_native_witnesses
            old_source=(candidate.get('legacy_sources') or {}).get(role) or {}
            retain_estimated_native_witnesses(clip_path,warp,sample_rate,role,{**old_source,'original_source_path':str(source),
                'original_source_sha256':grid['source_sha256'],'original_source_sample_rate':sr,'original_source_frames':grid['source_frames'],
                'decoder_executable':ffmpeg},report,prepared_audio=prepared)
            reports[role]=report
    if warp['anchors']!=original_anchors or warp['input_output_beat_mapping']!=original_mapping:
        raise ValueError('Confirmed source musical map changed during reference-only verification')
    warp['source_kick_alignment']=reports
    try:audit_warp_rates(warp,sample_rate,stage='after confirmed native source reference verification, before first stretch')
    except ValueError as exc:raise SourceWindowFailure(str(exc),role=next(iter(bindings)),evidence=deepcopy(warp.get('actual_timing_rate_audit',{}))) from exc
    warp['confirmed_native_onset_grid']={'binding_sha256':grid['binding_sha256'],'source_sha256':grid['source_sha256'],
        'source_anchors_unchanged':True,'shared_beat_mapping_unchanged':True,'source_frames_unchanged':True,'prepared_pcm_sha256':prepared_sha,
        'elapsed_seconds':time.perf_counter()-started,'source_only':True,'all_actual_output_gates_required':True}
    return reports
