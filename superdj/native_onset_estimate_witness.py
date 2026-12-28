"""Independent historical recovered-bass witnesses on a frozen causal clock.

A recovered bass-body event is not a primary front or a quarter-clock source.
It retains its physical source position, independently observable old mixture /
estimated signatures and required output views. No musical map is edited.
"""
from collections import OrderedDict
from pathlib import Path
import hashlib
import os
import threading
from uuid import uuid4

import numpy as np
import soundfile as sf
from scipy.signal import correlate

_BAND=(35,180)
_RATE=8000
_PRE=96
_POST=360
_SEARCH=280
_LIMIT=.003
_VIEWS={
    'native_estimate_mixture':('required_mixture_beats','native_estimate_mixture_templates_path'),
    'native_estimate_estimated':('required_estimated_beats','native_estimate_estimated_templates_path'),
}


def _historical_candidates(audio,rate,centres,legacy_source):
    """The old upper/body family and bass-only augmentation, without fitting a map."""
    from .kick_grid import (attack_events,isolated_events,repeated_attacks,
        repeated_waveform_family,augment_source_attacks)
    from .front_family import family_coverage
    band=tuple(legacy_source.get('attack_band_hz',(100,1400)))
    impulses=isolated_events(audio,rate,centres)
    if len(impulses)>=.9*len(centres):return [],{'route':'isolated impulse family; historical bass recovery not applicable'}
    rows=attack_events(audio,rate,centres,attack_band_hz=band);accepted=repeated_attacks(rows)
    residual=[{**r,'time':r['time']-r['centre']} for r in rows]
    native=repeated_attacks(residual,tolerance_seconds=.0125)
    if len(native)>len(accepted):
        by_index={r['index']:r for r in rows};accepted=[by_index[r['index']] for r in native]
    if not accepted and legacy_source.get('allow_variable_attack_family'):
        accepted=repeated_waveform_family(audio,rate,rows,attack_band_hz=band)
    if len(accepted)>=8:
        upper_rows=attack_events(audio,rate,centres,attack_band_hz=(180,1200));upper=repeated_attacks(upper_rows)
        local=repeated_attacks([{**r,'time':r['time']-r['centre']} for r in upper_rows],tolerance_seconds=.0125)
        if len(local)>len(upper):
            by_index={r['index']:r for r in upper_rows};upper=[by_index[r['index']] for r in local]
        by_index={r['index']:r for r in upper};pairs=[r['time']-by_index[r['index']]['time'] for r in accepted if r['index'] in by_index]
        if len(pairs)>=8 and .008<float(np.median(pairs))<.085 and float(np.percentile(pairs,90)-np.percentile(pairs,10))<.018 and family_coverage(accepted,upper)['supported_for_primary_clock']:
            band=(180,1200);accepted=upper
    accepted=augment_source_attacks(audio,rate,centres,accepted,attack_band_hz=band)
    if len(accepted)<8:return [],{'route':'historical established family too sparse for recovered bass', 'historical_primary_count':len(accepted)}
    known={r['index'] for r in accepted}
    recovered=[r for r in augment_source_attacks(audio,rate,centres,accepted,attack_band_hz=_BAND) if r['index'] not in known]
    return recovered,{'route':'historical bass-only augmentation; no legacy phase control',
                      'historical_primary_count':len(accepted),'candidate_count':len(recovered),'historical_primary_band_hz':list(band)}


def _templates(signal,centres):
    values=[]
    for t in centres:
        frame=round(t*_RATE)
        if frame<_PRE or frame+_POST>len(signal):raise ValueError('Native recovered bass lacks exact source context')
        values.append(signal[frame-_PRE:frame+_POST])
    return np.asarray(values,dtype='float32').reshape(-1,_PRE+_POST)


def _rows_on_band(signal,centres,templates):
    """Match in the cached detector PCM and report the matched sample time."""
    rows=[]
    for t,template in zip(centres,templates):
        target=round(t*_RATE);first=target-_PRE-_SEARCH;last=target+_POST+_SEARCH
        if first<0 or last>len(signal):rows.append({'time':float(t),'eligible':False});continue
        segment=signal[first:last];cross=correlate(segment,template,mode='valid',method='direct')
        power=np.convolve(segment**2,np.ones(len(template)),mode='valid')
        scores=cross/np.sqrt(np.maximum(power*np.sum(template**2),1e-30));peak=int(np.argmax(scores));outside=np.abs(np.arange(len(scores))-peak)>24
        margin=float(scores[peak]-np.max(scores[outside])) if outside.any() else 1.
        rows.append({'time':(target+peak-_SEARCH)/_RATE,'eligible':bool(scores[peak]>=.90 and margin>=.02 and 2<peak<len(scores)-3),
                     'template_correlation':float(scores[peak]),'alternative_peak_margin':margin})
    return rows


def _view(row,centre):
    return {'native_unique':bool(row.get('eligible')),'delay_seconds':float(row['time']-centre),
            'correlation':row.get('template_correlation'),'alternative_peak_margin':row.get('alternative_peak_margin')}


def _late(view):
    return bool(view['native_unique'] and abs(view['delay_seconds'])>_LIMIT+1e-12)


def _mapped_body(warp,source_seconds,sample_rate,role,beat):
    anchors=warp['anchors'];source_frames=np.asarray([a['source_frame'] for a in anchors]);output_frames=np.asarray([a['output_frame'] for a in anchors])
    frame=round((source_seconds-warp['trim_start_seconds'])*sample_rate)
    if np.any(np.diff(source_frames)<=0) or np.any(np.diff(output_frames)<=0) or not source_frames[0]<=frame<=source_frames[-1]:
        raise ValueError('Recovered body is outside the immutable source map')
    mapped=float(np.interp(frame,source_frames,output_frames))/sample_rate
    common=warp['input_output_beat_mapping'][role][beat]
    return {'beat':beat,'source_seconds':warp['trim_start_seconds']+frame/sample_rate,'output_seconds':mapped,
            'canonical_grid_output_seconds':common['output_seconds'],'source_body_offset_seconds':source_seconds-common['source_seconds'],
            'physical_body_offset_output_seconds':mapped-common['output_seconds'],'witness_only':True}


def _original_band(legacy_source):
    """One exact original decode per source while a small low-band RAM budget fits."""
    from .execution import current,sha256,identity
    from .native_onset_grid import decode_native_source,UnconfirmedGrid
    from .kick_grid import attack_band
    from .resources import memory_policy
    path=Path(legacy_source['original_source_path']).resolve(strict=True);sr=legacy_source['original_source_sample_rate'];frames=legacy_source['original_source_frames'];ffmpeg=legacy_source['decoder_executable']
    session=current();digest=session.digest if session else sha256;expected=legacy_source['original_source_sha256']
    if digest(path)!=expected:raise ValueError('Historical witness original source bytes changed')
    key=(expected,sr,frames,str(identity(ffmpeg)))
    def build():
        before=path.stat()
        try:audio=decode_native_source(path,ffmpeg,sample_rate=sr,expected_frames=frames)
        except UnconfirmedGrid as exc:raise RuntimeError('Cannot independently verify known historical source witness: '+str(exc)) from exc
        after=path.stat()
        if (before.st_size,before.st_mtime_ns,before.st_ctime_ns)!=(after.st_size,after.st_mtime_ns,after.st_ctime_ns) or digest(path)!=expected:
            raise ValueError('Historical witness original source changed during decode')
        if not np.isfinite(audio).all():raise ValueError('Nonfinite original signal for historical witness')
        result=attack_band(audio,sr,_BAND);result.flags.writeable=False
        return result
    if not session:return build()
    cap=min(32*1024**2,max(0,int(memory_policy()['buffer_budget_bytes'])//32))
    with session.lock:
        state=session.memo.setdefault(('native_estimate_original_band_v1',),{'entries':OrderedDict(),'bytes':0,'locks':{}})
        lock=state['locks'].setdefault(key,threading.Lock())
    with lock:
        with session.lock:
            if key in state['entries']:
                result=state['entries'][key];state['entries'].move_to_end(key);session.count('native_estimate_original_band_hits');return result
        result=build();session.count('native_estimate_original_band_builds')
        if result.nbytes<=cap:
            with session.lock:
                while state['entries'] and state['bytes']+result.nbytes>cap:
                    _,old=state['entries'].popitem(last=False);state['bytes']-=old.nbytes
                state['entries'][key]=result;state['bytes']+=result.nbytes
        return result


def _save(path,role,label,templates):
    """Exact idempotent artifact; a prior failed candidate cannot block recovery."""
    from .execution import current
    from .storage_budget import validate_storage_path
    data=np.asarray(templates,dtype='float32');digest=hashlib.sha256(str(data.shape).encode()+data.tobytes()).hexdigest()
    target=Path(path).with_name(Path(path).stem+f'-{role}-native-estimate-{label}-{digest[:20]}.npz');validate_storage_path(target)
    def same():
        with np.load(target,allow_pickle=False) as archive:
            if not np.array_equal(archive['templates'],data):raise ValueError('Historical witness artifact identity differs')
    if target.exists():same();return str(target)
    if current():current().check_storage()
    partial=target.with_name(target.name+'.'+uuid4().hex+'.partial');validate_storage_path(partial)
    try:
        with partial.open('xb') as f:
            np.savez_compressed(f,templates=data);f.flush();os.fsync(f.fileno())
        # Publish immutable content with no overwrite; another identical
        # producer is allowed only after its complete arrays are verified.
        try:os.link(partial,target)
        except FileExistsError:same()
        except OSError:
            if target.exists():same()
            elif os.name=='nt':
                try:os.rename(partial,target)  # Windows rename will not overwrite.
                except FileExistsError:same()
            else:raise
    finally:partial.unlink(missing_ok=True)
    if current():current().check_storage()
    return str(target)


def retain_estimated_native_witnesses(path,warp,sample_rate,role,legacy_source,source_report,*,prepared_audio=None):
    """Retain old independently visible recovered bass views without moving a beat."""
    from .kick_grid import attack_band
    from .derived_audio import derived_scope
    from .execution import current,sha256
    from .timing_safety import SourceWindowFailure
    report={'executed':False,'events':[],'required_mixture_beats':[],'required_estimated_beats':[],
            'unknown_candidates':[],'source_anchors_edited':False,'witnesses_are_not_primary_fronts':True,
            'timing_tolerance_seconds':_LIMIT,'support_equivalence':'no previous estimated source route supplied'}
    source_report['native_estimate_witnesses']=report
    if not (legacy_source or {}).get('path'):return report
    mapping=warp['input_output_beat_mapping'][role]
    if len(mapping)<10:return report
    stem=Path(legacy_source['path']);origin=float(legacy_source.get('source_start_seconds',0.));start=mapping[0]['source_seconds'];end=mapping[-1]['source_seconds']
    with sf.SoundFile(stem) as stream:
        rate=stream.samplerate;first=max(0,round((start-origin-.2)*rate));last=min(stream.frames,round((end-origin+.2)*rate))
        if last<=first:raise ValueError('Historical estimated witness source context unavailable')
        stream.seek(first);audio=stream.read(last-first,dtype='float32',always_2d=True)
    if not np.isfinite(audio).all():raise ValueError('Nonfinite historical estimated source witness')
    base=origin+first/rate;centres=[p['source_seconds']-base for p in mapping[1:-1]]
    with derived_scope():
        candidates,discovery=_historical_candidates(audio,rate,centres,legacy_source)
        report.update(executed=True,discovery=discovery,support_equivalence='historical candidate recovery independently retained; no primary promotion')
        if not candidates:return report
        if prepared_audio is None:
            with sf.SoundFile(path) as stream:
                if stream.samplerate!=sample_rate:raise ValueError('Historical prepared witness sample rate changed')
                prepared_audio=stream.read(dtype='float32',always_2d=True)
        if (prepared_audio.ndim!=2 or prepared_audio.shape[1]!=2 or abs(len(prepared_audio)-(warp['trim_end_seconds']-warp['trim_start_seconds'])*sample_rate)>1.01
                or not np.isfinite(prepared_audio).all()):
            raise ValueError('Historical recovered-bass witness does not bind exact prepared clip geometry')
        absolute=[base+r['time'] for r in candidates];relative=[t-warp['trim_start_seconds'] for t in absolute]
        prepared_band=attack_band(prepared_audio,sample_rate,_BAND);estimated_band=attack_band(audio,rate,_BAND)
        mixture_refs=_templates(prepared_band,relative);estimated_refs=_templates(estimated_band,[r['time'] for r in candidates])
        own_rows=_rows_on_band(prepared_band,relative,mixture_refs);estimate_rows=_rows_on_band(prepared_band,relative,estimated_refs)
        views=[(_view(a,t),_view(b,t))for a,b,t in zip(own_rows,estimate_rows,relative)]
        points=[];selected=[]
        for i,(r,t,(a,b)) in enumerate(zip(candidates,absolute,views)):
            beat=int(r['index'])+1;point={'beat':beat,'candidate_source_seconds':t,'native_mixture_reference':a,'native_estimated_percussion_reference':b,
                  'historical_candidate':{k:v for k,v in r.items() if isinstance(v,(bool,int,float,str))}}
            if _late(a) or _late(b):
                raise SourceWindowFailure('Recognized historical native bass reference contradicts the estimated attack position',role=role,evidence=point)
            if not (a['native_unique'] or b['native_unique']):
                report['unknown_candidates'].append({**point,'reason':'same historical candidate not independently recognizable in actual prepared mixture; unknown, not primary'});continue
            selected.append(i);points.append(point)
        if not selected:return report
        # Additional independent original comparison. An ambiguous original
        # shape cannot discard an already proven historical prepared view.
        original=_original_band(legacy_source);tr=[absolute[i] for i in selected];pr=[relative[i] for i in selected]
        original_refs=_templates(original,tr)
        oself=_rows_on_band(original,tr,original_refs);oestimate=_rows_on_band(original,tr,estimated_refs[selected]);poriginal=_rows_on_band(prepared_band,pr,original_refs)
        for j,i in enumerate(selected):
            point=points[j];a=_view(oself[j],tr[j]);b=_view(oestimate[j],tr[j]);c=_view(poriginal[j],pr[j]);point.update(
                original_mixture_reference=a,original_estimated_percussion_reference=b,prepared_original_reference=c,
                original_body_template_sha256=hashlib.sha256(original_refs[j].tobytes()).hexdigest())
            if _late(a) or _late(b) or (a['native_unique'] and _late(c)):
                raise SourceWindowFailure('Independently recognized original historical bass witness contradicts its physical source timing',role=role,evidence=point)
            event=_mapped_body(warp,tr[j],sample_rate,role,point['beat']);event['source_witness']=point;report['events'].append(event)
            if point['native_mixture_reference']['native_unique']:report['required_mixture_beats'].append(event['beat'])
            if point['native_estimated_percussion_reference']['native_unique']:report['required_estimated_beats'].append(event['beat'])
        report['native_estimate_mixture_templates_path']=_save(path,role,'mixture',mixture_refs[selected])
        report['native_estimate_estimated_templates_path']=_save(path,role,'estimated',estimated_refs[selected])
        digest=current().digest if current() else sha256
        report['estimated_source_sha256']=digest(stem);report['original_source_sha256']=legacy_source['original_source_sha256']
        return report


def witness_references(source_report):
    """Yield only independently certified historical required body signatures."""
    contract=source_report.get('native_estimate_witnesses') or {};events=contract.get('events') or []
    if not events:return
    beats=[event['beat'] for event in events]
    if len(set(beats))!=len(beats):raise ValueError('Native witness physical event identity duplicated')
    required_union=set()
    for view,(required_key,path_key) in _VIEWS.items():
        required=set(contract.get(required_key,[]));required_union.update(required)
        if not required<=set(beats):raise ValueError('Native witness required identities absent')
        if not required:continue
        with np.load(contract[path_key],allow_pickle=False) as archive:templates=archive['templates']
        if templates.shape!=(len(events),_PRE+_POST) or not np.isfinite(templates).all():raise ValueError('Native witness waveform geometry differs')
        chosen=[i for i,b in enumerate(beats) if b in required]
        yield view,[events[i] for i in chosen],templates[chosen]
    if required_union!=set(beats):raise ValueError('A retained native witness has no independently certified required view')


def audit_native_estimate_witnesses(audio,sample_rate,section_start_frame,source_report):
    """Measure actual body timings; results must never count as primary fronts."""
    from .kick_grid import template_attack_rows
    from .derived_audio import derived_scope
    measured=[];unknown=[]
    with derived_scope():
        for view,events,templates in witness_references(source_report):
            centres=[e['output_seconds']-section_start_frame/sample_rate for e in events]
            rows=template_attack_rows(audio,sample_rate,centres,templates,minimum_correlation=.90,attack_band_hz=_BAND)
            for event,centre,row in zip(events,centres,rows):
                expected=float(event['output_seconds']);base={'beat':event['beat'],'view':view,'expected_seconds':expected,
                      'grid_output_seconds':expected,'canonical_grid_output_seconds':event['canonical_grid_output_seconds'],
                      'witness_only':True,'template_correlation':row.get('template_correlation'),'alternative_peak_margin':row.get('alternative_peak_margin')}
                if row['eligible']:
                    measured.append({**base,'observed_seconds':section_start_frame/sample_rate+row['time'],'delay_seconds':float(row['time']-centre)})
                else:unknown.append({**base,'reason':'independently proven historical native bass witness not uniquely recognized in actual timed PCM'})
    return {'measured':measured,'unverified':unknown}


def verify_native_estimate_blended_witnesses(audio,sample_rate,outgoing_warp,incoming_warp,gains,components):
    """Independent actual body view, never a primary/shared-front vote."""
    from .kick_grid import template_attack_rows
    from .percussion import _foreground_identity_ambiguities
    from .integrity import _timing_limit_exceeded
    checks=[];pad=round(.2*sample_rate)
    def refused(role,view,event,centre,row,reason):
        error=ValueError('Combined historical native bass witness '+reason+'; review the rendered overlap')
        error.evidence={'stage':'actual combined historical bass witness','role':role+':'+view,'source_beat':event['beat'],
            'observed_output_seconds':centre,'observed_delay_seconds':float(row['time']-.2-centre) if row and row.get('eligible') else None,
            'template_correlation':row.get('template_correlation') if row else None,'tolerance_seconds':_LIMIT,
            'source_failure_ownership_assigned':False,'witness_only':True}
        raise error
    for role,warp in (('tail',outgoing_warp),('head',incoming_warp)):
        source=(warp or {}).get('source_kick_alignment',{}).get(role,{})
        if not (source.get('native_estimate_witnesses') or {}).get('events'):continue
        if components is not None and (set(components)!={'head','tail'} or any(x.shape!=audio.shape or not np.isfinite(x).all() for x in components.values())
                or np.max(abs(components['head']+components['tail']-audio),initial=0.)>2e-6):raise ValueError('Historical witness contributions do not reconstruct actual mixed PCM')
        start=warp['input_output_beat_mapping'][role][0]['output_seconds'];side='out' if role=='tail' else 'in';other='head' if role=='tail' else 'tail'
        for view,events,templates in witness_references(source):
            centres=[event['output_seconds']-start for event in events]
            curves=[gains[key] for key in ('bass_'+side,'drums_'+side) if key in gains]
            selected=[i for i,t in enumerate(centres) if 0<=round(t*sample_rate)<len(audio) and
                      (not curves or any(curve[round(t*sample_rate),0]>=.05 for curve in curves))]
            if not selected:continue
            events=[events[i] for i in selected];centres=[centres[i] for i in selected];templates=templates[selected]
            def rows(pcm):return template_attack_rows(np.pad(pcm,((pad,pad),(0,0))),sample_rate,[t+.2 for t in centres],templates,
                                                       minimum_correlation=.90,attack_band_hz=_BAND)
            raw=rows(audio);own=rows(components[role]) if components is not None else None
            late=lambda row,t:row['eligible'] and _timing_limit_exceeded(abs(row['time']-.2-t),_LIMIT,reference_seconds=max(1.,t))
            if own is not None:
                for event,centre,row in zip(events,centres,own):
                    if late(row,centre):refused(role,view,event,centre,row,'misses mapped body timing in its exact own PCM')
            ambiguities=_foreground_identity_ambiguities(audio,components[role],components[other],sample_rate,centres,raw,own,_BAND) if own is not None else {}
            measured=[];explained=[]
            for i,(event,centre,row) in enumerate(zip(events,centres,raw)):
                recovered=own[i] if own is not None else row
                raw_late=late(row,centre)
                if raw_late and (i not in ambiguities or not recovered['eligible'] or late(recovered,centre)):
                    refused(role,view,event,centre,row,'has an unexplained late raw-mix body identity')
                if not recovered['eligible']:refused(role,view,event,centre,recovered,'required same-source body remains unverified')
                if late(recovered,centre):refused(role,view,event,centre,recovered,'misses its frozen mapped body timing')
                raw_confirmed=bool(own is not None and row['eligible'] and not raw_late)
                if raw_confirmed and _timing_limit_exceeded(abs(row['time']-recovered['time']),_LIMIT,reference_seconds=max(1.,centre)):
                    refused(role,view,event,centre,recovered,'has inconsistent raw and exact own body timing')
                chosen=row if raw_confirmed else recovered
                if raw_late:explained.append({**ambiguities[i],'source_beat':event['beat'],'exact_mixture_reconstruction_verified':True,'raw_timing_contradiction_retained':True})
                measured.append({'seconds':centre,'source_beat':event['beat'],'delay_seconds':float(chosen['time']-.2-centre),
                    'own_delay_seconds':float(recovered['time']-.2-centre) if own is not None else None,
                    'raw_mixture_identity_confirmed':raw_confirmed,'correlation':chosen['template_correlation'],'witness_only':True,
                    'canonical_grid_seconds':event['canonical_grid_output_seconds']-start})
            checks.append({'role':role+':'+view,'witness_only':True,'recognized':measured,'required_source_seconds':centres,
                'raw_mixture_identity_ambiguities':explained,'audible_source_events':len(centres),'unverified_source_seconds':[],
                'raw_mixture_unverified_seconds':[r['seconds']for r in measured if not r['raw_mixture_identity_confirmed']],
                'attack_band_hz':list(_BAND),'maximum_error_seconds':max(abs(r['delay_seconds']) for r in measured),
                'coverage_status':'historically required body timing at its frozen mapped physical position; not a primary front or paired-clock vote'})
    return checks
