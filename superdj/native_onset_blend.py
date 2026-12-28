"""Canonical source-bound causal fronts on the actual overlap PCM.

This is an additional independent measurement view. It neither edits audio
nor replaces the legacy primary, bass, local coverage or master checks.
"""
import numpy as np

from .native_onset_grid import (REFERENCE_BAND, REFERENCE_RATE, REFERENCE_PRE,
    REFERENCE_FULL_POST, REFERENCE_INITIAL_POST, REFERENCE_SEARCH,
    causal_reference_band, match_reference_templates)


_LIMIT=.003
_FULL='canonical_primary'
_SHORT='canonical_initial_front'


def _late(row,centre):
    from .integrity import _timing_limit_exceeded
    return bool(row and row['eligible'] and _timing_limit_exceeded(abs(row['time']-centre),_LIMIT,
        reference_seconds=max(1.,abs(centre),abs(row['time']))))


def _disagrees(a,b,centre):
    from .integrity import _timing_limit_exceeded
    return bool(a and b and a['eligible'] and b['eligible'] and _timing_limit_exceeded(abs(a['time']-b['time']),_LIMIT,
        reference_seconds=max(1.,abs(centre),abs(a['time']),abs(b['time']))))


def _short_identity(view,centre):
    full,short=view.get(_FULL),view.get(_SHORT)
    return bool(full and short and full['eligible'] and short['eligible'] and not _disagrees(full,short,centre))


def _issues(view,centre):
    full,short=view.get(_FULL),view.get(_SHORT);issues=[]
    if _late(full,centre):issues.append(_FULL)
    # A short-only peak does not independently identify its original source
    # event. Retain the candidate as unknown; the mandatory scalar identity
    # and coverage gates below still refuse if it cannot be recognized.
    if full and full['eligible'] and _late(short,centre):issues.append(_SHORT)
    if _disagrees(full,short,centre):issues.append('full_short_timing_disagreement')
    return issues


def _strong(view,centre,need_short):
    if _issues(view,centre):return False
    labels=(_FULL,_SHORT) if need_short else (_FULL,)
    return all(view.get(kind,{}).get('eligible') and view[kind].get('template_correlation',0.)>=.98
        and view[kind].get('alternative_peak_margin',0.)>=.05 for kind in labels)


def _routing(gains,side,centre,sample_rate,frames):
    """Use authored routing, never a favorable measured peak, to waive shape."""
    frame=round(centre*sample_rate)
    if not 0<=frame<frames:return False,False,'event outside actual overlap'
    curves={kind:np.asarray(gains[kind+'_'+side]).reshape(-1) for kind in ('bass','mid','high','drums') if kind+'_'+side in gains}
    cells={name:np.asarray(values).reshape(-1) for name,values in gains.items() if name.startswith('mid_cell_') and name.endswith('_'+side)}
    if not curves:return True,False,'source routing unavailable'
    # Search and template context must physically exist in the actual overlap;
    # do not invent source context by padding the beginning or end with zeros.
    pre=(REFERENCE_PRE+REFERENCE_SEARCH)*sample_rate/REFERENCE_RATE
    post=(REFERENCE_FULL_POST+REFERENCE_SEARCH)*sample_rate/REFERENCE_RATE
    first=frame-int(np.ceil(pre));last=frame+int(np.ceil(post))
    audible=any(np.max(x[max(0,first):min(frames,last)],initial=0.)>=.05 for x in (*curves.values(),*cells.values()))
    if not audible:return False,False,'all known source bands below audible gain'
    if not any(frame<len(x) and x[frame]>=.05 for x in (*curves.values(),*cells.values())):
        return True,False,'authored gain below audible threshold at the native front; neighbouring active waveform retained as an observation'
    if first<0 or last>frames:return True,False,'actual overlap lacks complete front template/search context'
    if not {'bass','mid','high'}<=curves.keys():return True,False,'incomplete authored full-spectrum gain evidence'
    local=[curve[first:last] for curve in (*curves.values(),*cells.values())]
    if any(len(part)!=last-first or not np.isfinite(part).all() for part in local):raise ValueError('Canonical source routing does not bind actual overlap frames')
    scalar=bool(np.max(np.maximum.reduce(local)-np.minimum.reduce(local),initial=0.)<=1e-9)
    return True,scalar,None if scalar else 'independent spectral/percussion routing changes the native waveform'


def _events(warp,role,gains,sample_rate,frames):
    source=(warp or {}).get('source_kick_alignment',{}).get(role,{})
    paths={_FULL:source.get('canonical_front_attack_templates_path'),
           _SHORT:source.get('canonical_initial_front_attack_templates_path')}
    if not any(paths.values()):return []
    if not all(paths.values()) or not source.get('events'):
        raise ValueError('Canonical native front references are incomplete before actual blend audit')
    contract=source.get('native_mixture_reference',{})
    if any(kind+suffix not in contract for kind in paths for suffix in ('_visible_beats','_required_beats')):
        raise ValueError('Canonical native visibility contract missing before actual blend audit')
    all_events=source['events'];ids=[event['beat'] for event in all_events]
    if len(set(ids))!=len(ids):raise ValueError('Canonical native event identity is not unique')
    templates={}
    for kind,path in paths.items():
        with np.load(path,allow_pickle=False) as archive:templates[kind]=archive['templates']
    full,short=templates[_FULL],templates[_SHORT]
    if (full.shape!=(len(ids),REFERENCE_PRE+REFERENCE_FULL_POST) or short.shape!=(len(ids),REFERENCE_PRE+REFERENCE_INITIAL_POST)
            or not np.isfinite(full).all() or not np.isfinite(short).all() or not np.array_equal(short,full[:,:short.shape[1]])):
        raise ValueError('Canonical actual blend references are not the same source event full and 24ms prefix')
    visible={kind:set(contract[kind+'_visible_beats']) for kind in paths}
    required={kind:set(contract[kind+'_required_beats']) for kind in paths}
    if (not visible[_SHORT]<=visible[_FULL] or any(not required[k]<=visible[k] or not visible[k]<=set(ids) for k in paths)):
        raise ValueError('Canonical visibility does not bind source event identities')
    start=warp['input_output_beat_mapping'][role][0]['output_seconds']
    side='out' if role=='tail' else 'in';events=[]
    for i,event in enumerate(all_events):
        if event['beat'] not in visible[_FULL]:continue
        centre=float(event['output_seconds']-start)
        audible,scalar,why=_routing(gains,side,centre,sample_rate,frames)
        if not audible:continue
        kinds=[kind for kind in paths if event['beat'] in visible[kind]]
        events.append({'beat':event['beat'],'centre':centre,'frame':round(centre*sample_rate),
            'scalar_shape':scalar,'route_uncertainty':why,'templates':{kind:templates[kind][i] for kind in kinds},
            'required':{kind for kind in kinds if scalar and event['beat'] in required[kind]}})
    return events


def _measure(audio,sample_rate,events):
    result=[{} for _ in events]
    for kind in (_FULL,_SHORT):
        selected=[i for i,event in enumerate(events) if kind in event['templates']]
        if not selected:continue
        rows=match_reference_templates(audio,sample_rate,[events[i]['centre'] for i in selected],
            [events[i]['templates'][kind] for i in selected],band=REFERENCE_BAND,minimum_correlation=.90,minimum_margin=.02)
        if len(rows)!=len(selected):raise ValueError('Canonical actual blend matcher changed event count')
        for i,row in zip(selected,rows):result[i][kind]=row
    return result


def _additive_explanation(role,event,raw,own,other_events,other_rows,signals,sample_rate):
    """Only exact reconstructing contributions can explain a contradictory mix."""
    centre=event['centre'];need_short=_SHORT in event['templates']
    if signals is None or not _strong(own,centre,need_short):return None
    other='head' if role=='tail' else 'tail'
    # A directly verified simultaneous pair gives a physical explanation, not
    # a new guessed source observation. The raw contradiction stays reported.
    for candidate,view in zip(other_events,other_rows):
        if candidate['frame']!=event['frame'] or not _strong(view,candidate['centre'],_SHORT in candidate['templates']):continue
        if all(not _disagrees(a,b,centre) for a in own.values() for b in view.values()):
            return {'classification':'additive waveform interference; both exact native fronts independently verified',
                    'other_native_source_beat':candidate['beat'],'exact_mixture_reconstruction_verified':True}
    # Existing foreground-attribution principle: an actual other contribution
    # that explains the raw peak must dominate and reconstruct its waveform.
    # Check every eligible late view, not only the most favorable raw match.
    adverse=[row for row in raw.values() if _late(row,centre)]
    if not adverse and _disagrees(raw.get(_FULL),raw.get(_SHORT),centre):adverse=[raw[_FULL],raw[_SHORT]]
    if not adverse:return None
    certificates=[]
    for row in adverse:
        stamp=round(row['time']*REFERENCE_RATE);first=stamp-REFERENCE_PRE;last=stamp+REFERENCE_FULL_POST
        if first<0 or last>len(signals['mix']):return None
        a,b,c=(signals[name][first:last] for name in ('mix',role,other))
        powers=[float(np.dot(x,x)) for x in (a,b,c)]
        if min(powers)<=1e-20:return None
        cosine=float(np.dot(a,c)/np.sqrt(powers[0]*powers[2]));dominance=powers[2]/powers[1]
        if cosine<.98 or dominance<4:return None
        certificates.append({'raw_seconds':row['time'],'raw_other_cosine':cosine,'other_to_own_band_power_ratio':dominance})
    return {'classification':'known other exact foreground explains the contradictory raw waveform',
            'exact_mixture_reconstruction_verified':True,'raw_waveform_certificates':certificates}


def _failure(role,event,kind,row,reason,**details):
    error=ValueError('Combined canonical percussion front '+reason+'; review the rendered overlap')
    error.evidence={'stage':'actual combined canonical individual percussion front','role':role+':'+kind,
        'observed_output_seconds':event['centre'],'source_beat':event['beat'],
        'observed_delay_seconds':float(row['time']-event['centre']) if row and row.get('eligible') else None,
        'template_correlation':row.get('template_correlation') if row else None,
        'alternative_peak_margin':row.get('alternative_peak_margin') if row else None,
        'tolerance_seconds':_LIMIT,'source_failure_ownership_assigned':False,**details}
    raise error


def verify_canonical_blended_fronts(audio,sample_rate,outgoing_warp,incoming_warp,gains,components):
    """Measure the exact native front on final mix and known routed contributions."""
    events={role:_events(warp,role,gains,sample_rate,len(audio)) for role,warp in (('tail',outgoing_warp),('head',incoming_warp))}
    if not any(events.values()):return [],[]
    if components is not None and (set(components)!={'head','tail'} or any(x.shape!=audio.shape or not np.isfinite(x).all() for x in components.values())
            or np.max(abs(components['head']+components['tail']-audio),initial=0.)>2e-6):
        raise ValueError('Canonical verification components do not reconstruct actual mixed PCM')
    raw={role:_measure(audio,sample_rate,rows) for role,rows in events.items()}
    own={role:_measure(components[role],sample_rate,rows) if components is not None else [{} for _ in rows] for role,rows in events.items()}
    signals=None;checks=[];gaps=[]
    for role,role_events in events.items():
        other='head' if role=='tail' else 'tail'
        measured={_FULL:[],_SHORT:[]};unverified={_FULL:[],_SHORT:[]};ambiguities={_FULL:[],_SHORT:[]};unknown_short=[]
        for event,raw_view,own_view in zip(role_events,raw[role],own[role]):
            centre=event['centre'];issues=_issues(own_view,centre)
            for label,view in (('raw',raw_view),('exact own contribution',own_view)):
                candidate=view.get(_SHORT)
                if candidate and candidate['eligible'] and not view.get(_FULL,{}).get('eligible'):
                    unknown_short.append({'seconds':centre,'source_beat':event['beat'],'view':label,
                        'candidate_delay_seconds':float(candidate['time']-centre),'correlation':candidate.get('template_correlation'),
                        'alternative_peak_margin':candidate.get('alternative_peak_margin'),
                        'status':'short candidate does not independently identify its original full native event; not measured timing'})
            if issues:
                kind=issues[0] if issues[0] in event['templates'] else _SHORT
                _failure(role,event,kind,own_view.get(kind),'misses the shared clock in its exact own contribution',own_evidence=own_view,raw_evidence=raw_view)
            raw_issues=_issues(raw_view,centre);explanation=None
            if raw_issues:
                if components is not None:
                    if signals is None:signals={key:causal_reference_band(x,sample_rate,REFERENCE_BAND) for key,x in {'mix':audio,**components}.items()}
                    explanation=_additive_explanation(role,event,raw_view,own_view,events[other],own[other],signals,sample_rate)
                if explanation is None:
                    kind=raw_issues[0] if raw_issues[0] in event['templates'] else _SHORT
                    _failure(role,event,kind,raw_view.get(kind),'has an unexplained late or contradictory raw-mix identity',own_evidence=own_view,raw_evidence=raw_view)
            for kind in event['templates']:
                a,b=raw_view.get(kind,{}),own_view.get(kind,{})
                raw_ok=bool(a.get('eligible') and not raw_issues and (kind!=_SHORT or _short_identity(raw_view,centre)))
                own_ok=bool(b.get('eligible') and (kind!=_SHORT or _short_identity(own_view,centre)))
                if components is not None and raw_ok and own_ok and _disagrees(a,b,centre):
                    _failure(role,event,kind,b,'has inconsistent raw and own same-event timing',own_evidence=own_view,raw_evidence=raw_view)
                raw_confirmed=bool(components is not None and raw_ok and own_ok)
                selected=a if raw_confirmed or (components is None and raw_ok) else (b if own_ok else None)
                if explanation is not None:
                    ambiguities[kind].append({'seconds':centre,'source_beat':event['beat'],'raw_evidence':raw_view,
                        'own_evidence':own_view,'raw_timing_contradiction_retained':True,**explanation})
                if selected is None:
                    unverified[kind].append(centre)
                    gaps.append({'role':role+':'+kind,'seconds':centre,'source_beat':event['beat'],
                        'status':event['route_uncertainty'] or 'canonical native identity unverified in actual routed waveform',
                        'raw_evidence':a,'own_evidence':b,'ordinary_blend_gates_retained':True})
                    if kind in event['required']:
                        _failure(role,event,kind,selected,'required scalar-routed same-event identity remains unverified',own_evidence=own_view,raw_evidence=raw_view)
                    continue
                delays=[float(selected['time']-centre)]
                if raw_confirmed:delays.append(float(b['time']-centre))
                measured[kind].append({'seconds':centre,'source_beat':event['beat'],'delay_seconds':delays[0],
                    'correlation':selected['template_correlation'],'alternative_peak_margin':selected['alternative_peak_margin'],
                    'raw_mixture_identity_confirmed':raw_confirmed,'raw_delay_seconds':float(a['time']-centre) if raw_ok else None,
                    'own_delay_seconds':float(b['time']-centre) if own_ok else None,'paired_timing_delays_seconds':delays,
                    'measurement_view':'raw and exact own canonical same-event identity' if raw_confirmed else
                        ('exact own contribution; raw identity unresolved' if components is not None else 'raw only; own contribution unavailable')})
        for kind in (_FULL,_SHORT):
            relevant=[event for event in role_events if kind in event['templates']]
            if not relevant:continue
            scalar={event['centre'] for event in relevant if event['scalar_shape']};required={event['centre'] for event in relevant if kind in event['required']}
            verified_scalar={row['seconds'] for row in measured[kind]}&scalar;minimum=min(8,len(scalar))
            if len(verified_scalar)<minimum:
                event=next(e for e in relevant if e['centre'] in scalar-verified_scalar)
                _failure(role,event,kind,None,'scalar-routed native coverage remains unverified',verified_scalar_events=len(verified_scalar),coverage_minimum_matches=minimum)
            checks.append({'role':role+':'+kind,'audible_source_events':len(relevant),'recognized':measured[kind],
                'unverified_source_seconds':unverified[kind],'attack_band_hz':list(REFERENCE_BAND),
                'raw_mixture_unverified_seconds':[row['seconds'] for row in measured[kind] if not row['raw_mixture_identity_confirmed']]+unverified[kind],
                'raw_mixture_identity_ambiguities':ambiguities[kind],'native_observable_source_events':len(relevant),
                'native_unresolved_same_event_candidates':unknown_short if kind==_SHORT else [],
                'scalar_routed_source_events':len(scalar),'coverage_minimum_matches':minimum,'observed_native_unique_events':len(measured[kind]),
                'required_source_seconds':sorted(required),'maximum_error_seconds':max((abs(d) for row in measured[kind] for d in row['paired_timing_delays_seconds']),default=None),
                'coverage_status':'canonical scalar-routed identity and observable timing checked; independent spectral routing uncertainty explicit; ordinary gates retained'})
    return checks,gaps
