"""Opt-in approximate-duration programmes with bounded, context-local recovery.

Selection and ordering are not audio acceptance. Every proposed programme goes
through the ordinary compact planner, finite local renderer, actual chapter
gate, mastering and verified export. Only an exhausted *musical* transition
or typed pacing failure admits another physically distinct proposal. I/O,
resource, service and render-index debt failures propagate without source bans.
"""
from __future__ import annotations

from collections import deque
from copy import copy, deepcopy
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import time


class ProgrammePacingError(ValueError):
    def __init__(self, audit):
        self.audit = audit
        super().__init__(f'Approximate-duration programme refused: {audit["duration_seconds"]:.1f}s '
                         f'outside/alongside {audit["minimum_seconds"]:.1f}–{audit["maximum_seconds"]:.1f}s; '
                         f'{audit["normal_count"]}/{audit["track_count"]} ordinary chapters, '
                         f'{audit["minimum_normal_count"]} required; {audit["reason"]}')


class ProgrammeExhausted(ValueError):
    """No qualifying programme was verified; never a short-set success."""
    def __init__(self, report):
        self.report=report
        best=report.get('best_prediction') or {}
        length=best.get('duration_seconds')
        capacity=report.get('capacity') or {}
        if capacity.get('proved_shortage'):
            detail=(f'conservative structural upper bound {capacity["maximum_seconds"]:.1f}s, '
                    f'shortfall at least {capacity["shortfall_seconds"]:.1f}s')
        else:
            detail=f'best metadata duration {length:.1f}s, minimum {report["request"]["minimum_seconds"]:.1f}s' if length is not None else 'no complete qualifying metadata plan'
        super().__init__(f'Programme not delivered: {detail}; {report["audio_attempts"]} distinct audio attempts, '
                         f'{report["candidate_pool_count"]} unique candidate sources, '
                         f'{report["proposal_attempts"]} bounded proposals. Original refusals and debt retained; '
                         'provide additional compatible unused material or a different duration request.')


class ProgrammeCapacityExhausted(ProgrammeExhausted):
    """The complete available source pool has an upper bound below the request."""


@dataclass(frozen=True)
class ProgrammeRequest:
    target_seconds: float
    chapter_seconds: float = 210.
    reserve_count: int | None = None
    count: int | None = None
    max_exceptions: int | None = None

    def __post_init__(self):
        if not math.isfinite(float(self.target_seconds)) or not 360 <= self.target_seconds <= 86400:
            raise ValueError('Approximate multi-track duration must be 360–86400 seconds')
        if not math.isfinite(float(self.chapter_seconds)) or not 180 <= self.chapter_seconds <= 240:
            raise ValueError('Programme chapter target must be 180–240 seconds')
        if self.reserve_count is not None and (type(self.reserve_count) is not int or not 0 <= self.reserve_count <= 32):
            raise ValueError('Reserve count must be an integer from 0 to 32')
        if self.count is not None and (type(self.count) is not int or self.count < 2):
            raise ValueError('An explicit programme count must be at least two')
        if self.max_exceptions is not None and (type(self.max_exceptions) is not int or self.max_exceptions<0):
            raise ValueError('Maximum exceptional chapters must be a nonnegative integer')

    @property
    def target_count(self):
        return self.count or max(2, round(self.target_seconds/self.chapter_seconds))

    @property
    def reserves(self):
        return self.reserve_count if self.reserve_count is not None else min(12,max(4,math.ceil(self.target_count/5)))

    @property
    def minimum_seconds(self):return .9*self.target_seconds

    @property
    def maximum_seconds(self):return 1.1*self.target_seconds

    def as_dict(self):
        return {'target_seconds':float(self.target_seconds),'minimum_seconds':self.minimum_seconds,
                'maximum_seconds':self.maximum_seconds,'chapter_target_seconds':float(self.chapter_seconds),
                'target_count':self.target_count,'explicit_count':self.count,'reserve_count':self.reserves,
                'max_chapter_exceptions':self.max_exceptions,
                'minimum_ordinary_fraction':.8,'ordinary_range_seconds':[180.,240.],
                'chapter_range_seconds':[120.,300.]}


def request_from_args(args):
    target=getattr(args,'duration_seconds',None)
    reserve=getattr(args,'reserve_count',None)
    exceptions=getattr(args,'max_chapter_exceptions',None)
    if target is None:
        if reserve is not None or exceptions is not None:raise ValueError('Programme reserve/exception options require --duration-seconds')
        return None
    if getattr(args,'long_play',False):raise ValueError('Approximate ordinary programme cannot override its 3–4 minute chapter contract with --long-play')
    if getattr(args,'allow_hard_cut',False) or getattr(args,'allow_unverified',False) or getattr(args,'tempo_conflict_policy','sync')!='sync':
        raise ValueError('Approximate programme requires the ordinary verified shared-phase SYNC renderer')
    chapter=getattr(args,'track_play_seconds',None)
    return ProgrammeRequest(float(target),210. if chapter is None else float(chapter),reserve,getattr(args,'count',None),exceptions)


def _probe(path,ffprobe):
    result=subprocess.run([str(ffprobe),'-v','error','-select_streams','a:0',
        '-show_entries','stream=sample_rate,duration:format=duration','-of','json',str(path)],
        check=True,capture_output=True,timeout=30,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    data=json.loads(result.stdout);stream=data['streams'][0]
    duration=stream.get('duration')
    try:duration=float(duration)
    except (TypeError,ValueError):duration=float(data['format']['duration'])
    rate=int(stream['sample_rate'])
    if not math.isfinite(duration) or duration<=0 or not 0<rate<=768000:raise ValueError('Invalid native duration or rate')
    return duration,rate


def rolling_pool_options(args):
    """Before analysis only. The exact combined preflight remains mandatory."""
    if getattr(args, 'rolling_storage', False):
        from .execution import current
        session = current()
        if session is not None:
            return {'rolling_limit_bytes': session.work_budget.maximum}
    return {}


def _defer_source(duration, rate, rolling_limit_bytes):
    if rolling_limit_bytes is None:
        return False
    from .resources import rolling_deck_floor
    return rolling_deck_floor(duration, rate) > rolling_limit_bytes


def select_pool(files, request, *, ffprobe='ffprobe', seed=0, allow_repeats=False, probe=None,
                fingerprint=None, history_filter=None, rolling_limit_bytes=None):
    """Probe folder metadata until enough long, unique sources + small reserves.

    No audio/model analysis of the entire library. If comfortable material is
    insufficient, examine the remaining folder metadata once, then return a
    bounded best-duration pool. Selection is deterministic for the same input.
    """
    from .history import content_hash,track_key,unseen_files
    started=time.perf_counter();files=[Path(p).resolve(strict=True) for p in files]
    if not allow_repeats:
        files,previous=(history_filter or unseen_files)(files)
    else:previous=[]
    files=list(files);probe=probe or (lambda path:_probe(path,ffprobe));fingerprint=fingerprint or content_hash
    ordered=sorted(files,key=lambda p:str(p).casefold());random.Random(seed).shuffle(ordered)
    # File size is only a cheap inspection order, never a duration admission.
    ordered.sort(key=lambda p:p.stat().st_size,reverse=True)
    wanted=request.target_count+request.reserves;comfortable=min(300.,request.chapter_seconds+60.)
    candidates=[];excluded=[];hashed={};seen_comfortable=set();comfortable_names=set();probed=0
    deferred={}
    for path in ordered:
        probed+=1
        try:duration,rate=probe(path)
        except (subprocess.CalledProcessError,ValueError,KeyError,IndexError) as error:
            excluded.append({'path':str(path),'reason':'unreadable audio metadata','detail':str(error)[:200]});continue
        # Executable absence, timeouts, permission/storage errors are service
        # errors, not musical refusals. They deliberately propagate.
        if duration<60:
            excluded.append({'path':str(path),'reason':'native source below one minute','duration_seconds':duration});continue
        if _defer_source(duration,rate,rolling_limit_bytes):
            deferred[str(path)]=[float(duration),int(rate)]
            continue
        key=track_key(path)
        candidates.append({'path':str(path),'duration_seconds':float(duration),'sample_rate':int(rate),'track_key':key})
        if duration>=comfortable and key not in comfortable_names:
            digest=fingerprint(path);hashed[path]=digest
            if digest not in seen_comfortable:
                seen_comfortable.add(digest);comfortable_names.add(key)
        if len(seen_comfortable)>=wanted:break
    candidates.sort(key=lambda row:(-min(row['duration_seconds'],comfortable),str(row['path']).casefold()))
    unique=[];names=set();hashes=set()
    for row in candidates:
        path=Path(row['path']);key=row['track_key'];digest=hashed.get(path) or fingerprint(path)
        if key in names or digest in hashes:
            excluded.append({'path':str(path),'reason':'duplicate recording/name within candidate pool'});continue
        names.add(key);hashes.add(digest);row={**row,'source_sha256':digest};unique.append(row)
        if len(unique)>=wanted:break
    usable=len(unique);primary=min(request.target_count,usable)
    if request.count is not None and usable<request.count or primary<math.ceil(request.minimum_seconds/240):
        if deferred:
            from .storage_budget import StorageLimitError
            raise StorageLimitError('Rolling source pool too small after individual deck admission. '
                                    'No deferred recording was marked as a musical refusal.')
        raise ValueError(f'Not enough unique unused sources for the requested programme: {usable} suitable metadata candidates, '
                         f'{request.target_count} intended tracks (+{request.reserves} reserves); '
                         f'at least {math.ceil(request.minimum_seconds/240)} ordinary-length slots needed. No repeated or partial export.')
    tracks=[{'id':f'track_{i:02}','path':row['path']} for i,row in enumerate(unique,1)]
    selected_paths={row['path'] for row in unique};excluded_paths={row['path'] for row in excluded}
    # Keep a lightweight deterministic backlog. Only the next bounded reserve
    # batch is probed/analyzed if every current distinct proposal is exhausted.
    remaining=[row['path'] for row in candidates if row['path'] not in selected_paths|excluded_paths]
    inspected={str(p) for p in ordered[:probed]}
    remaining.extend(str(p) for p in ordered if str(p) not in inspected and str(p) not in selected_paths|excluded_paths)
    # Keep these unselected recordings available to a later run under a
    # different limit. Do not lose their probes or promote them to a ban.
    remaining=list(dict.fromkeys([*remaining,*deferred]))
    return {'tracks':tracks,'selection':'automatic approximate-duration folder selection',
            'programme':{**request.as_dict(),'automatic_selection':True,'allow_repeats':bool(allow_repeats),
                         'primary_ids':[t['id'] for t in tracks[:primary]],'reserve_ids':[t['id'] for t in tracks[primary:]],
                         'source_probes':unique,'folder_files':len(files),'probed_files':probed,
                         'remaining_paths':remaining,
                         'remaining_probes':{**{row['path']:[row['duration_seconds'],row['sample_rate']] for row in candidates if row['path'] in set(remaining)},**deferred},
                         'excluded_previous_sources':previous,'excluded_metadata_sources':excluded,
                         'selection_seconds':time.perf_counter()-started}}


def expand_reserve_batch(playlist,records,request,*,ffprobe='ffprobe',probe=None,fingerprint=None,
                         rolling_limit_bytes=None):
    """Consume only a small next distinct reserve batch; never re-probe a path."""
    from .history import content_hash,track_key,read_history,import_cue_folder
    from .cues import runtime_config
    meta=playlist.get('programme') or {}
    if not meta.get('automatic_selection') or not request.reserves:return []
    remaining=deque(meta.get('remaining_paths',[]));known=meta.get('remaining_probes',{})
    used={'sources':{}};allow_repeats=bool(meta.get('allow_repeats'))
    if not allow_repeats:
        ready=runtime_config().get('delivery_root')
        if ready:import_cue_folder(ready)
        used=read_history()
    used_names={r['track_key'] for r in used['sources'].values()} if not allow_repeats else set()
    used_hashes=set(used['sources']) if not allow_repeats else set()
    names={track_key(r['path']) for r in records};hashes={_source_identity(r) for r in records}
    probe=probe or (lambda path:_probe(path,ffprobe));fingerprint=fingerprint or content_hash
    new=[];excluded=meta.setdefault('excluded_metadata_sources',[])
    deferred={}
    while remaining and len(new)<request.reserves:
        raw=remaining.popleft();path=Path(raw)
        if not path.is_file():
            excluded.append({'path':raw,'reason':'source unavailable during reserve expansion'});continue
        key=track_key(path)
        if key in names or key in used_names:
            excluded.append({'path':raw,'reason':'reserve duplicate/completed normalized name'});continue
        try:
            if raw in known:duration,rate=known.pop(raw)
            else:duration,rate=probe(path);meta['probed_files']=meta.get('probed_files',0)+1
        except (subprocess.CalledProcessError,ValueError,KeyError,IndexError) as error:
            excluded.append({'path':raw,'reason':'unreadable reserve metadata','detail':str(error)[:200]});continue
        if duration<60:
            excluded.append({'path':raw,'reason':'native reserve below one minute','duration_seconds':duration});continue
        if _defer_source(duration,rate,rolling_limit_bytes):
            deferred[raw]=[float(duration),int(rate)]
            continue
        digest=fingerprint(path)
        if digest in hashes or digest in used_hashes:
            excluded.append({'path':raw,'reason':'reserve duplicate/completed recording hash'});continue
        names.add(key);hashes.add(digest)
        n=len(playlist['tracks'])+1;existing_ids={t['id'] for t in playlist['tracks']}
        while f'track_{n:02}' in existing_ids:n+=1
        track={'id':f'track_{n:02}','path':str(path.resolve())}
        playlist['tracks'].append(track);meta['reserve_ids'].append(track['id'])
        meta['source_probes'].append({'path':track['path'],'duration_seconds':float(duration),'sample_rate':int(rate),'track_key':key,'source_sha256':digest})
        new.append(track)
    meta['remaining_paths']=[*remaining,*deferred]
    if deferred:
        meta.setdefault('remaining_probes',{}).update(deferred)
    return new


def run_playlist(args,request):
    """Freeze one source pool before resource admission and analysis."""
    from .storage import read_json,write_json
    from .storage_budget import validate_storage_path
    work=Path(args.work);validate_storage_path(work)
    saved_path=work/'programme_playlist.json'
    job_path=work/'programme_job.json'
    output=Path(args.output).resolve()
    if any((output/f'{args.name}.{extension}').exists() for extension in ('flac','mp3')):
        raise FileExistsError('A verified output already exists; choose a different programme name')
    job={'schema_version':1,'output':str(output),'name':args.name,'request':request.as_dict(),
         'allow_repeats':bool(getattr(args,'allow_repeats',False)),
         'workflow':{key:getattr(args,key,None) for key in ('style','harmonic_mode','energy_arc','mode')}}
    if job_path.is_file() and read_json(job_path)!=job:
        raise ValueError('Retained programme work belongs to a different output or duration request')
    saved=read_json(saved_path) if saved_path.is_file() else None
    if args.playlist:
        playlist=read_json(args.playlist)
        if saved is not None and (playlist.get('programme') or {}).get('automatic_selection'):
            append_new_folder_sources(saved,playlist['programme'].get('remaining_paths',[]),allow_repeats=job['allow_repeats'])
    else:
        from .make import collect
        files=collect([args.folder])
        if saved is not None and (saved.get('programme') or {}).get('automatic_selection'):
            available=set(files)
            if not all(Path(track['path']).resolve() in available for track in saved['tracks']):
                raise ValueError('Retained programme includes a source outside the supplied folder')
            append_new_folder_sources(saved,files,allow_repeats=job['allow_repeats'])
            playlist=saved
        else:
            playlist=select_pool(files,request,ffprobe=args.ffprobe,seed=args.seed or 0,
                                 allow_repeats=getattr(args,'allow_repeats',False), **rolling_pool_options(args))
    if saved is not None:
        playlist=_resume_playlist(playlist,saved,request,
                                  allow_repeats=job['allow_repeats'],ffprobe=args.ffprobe)
    write_json(job_path,job)
    write_json(saved_path,playlist)
    args._programme_playlist=playlist
    return playlist


def append_new_folder_sources(playlist, files, *, allow_repeats=False):
    """Keep the retained identities and admit genuinely new folder arrivals."""
    meta=playlist.get('programme') or {}
    if not meta.get('automatic_selection'):return []
    known={Path(track['path']).resolve() for track in playlist['tracks']}
    known.update(Path(path).resolve() for path in meta.get('remaining_paths',[]))
    for field in ('excluded_previous_sources','excluded_metadata_sources'):
        known.update(Path(row['path']).resolve() for row in meta.get(field,[]) if row.get('path'))
    arrivals=sorted({Path(path).resolve() for path in files}-known,key=lambda path:str(path).casefold())
    if not arrivals:return []
    if not allow_repeats:
        from .history import unseen_files
        arrivals,previous=unseen_files(arrivals)
        meta.setdefault('excluded_previous_sources',[]).extend(previous)
    new=[str(path) for path in arrivals]
    meta.setdefault('remaining_paths',[]).extend(new)
    meta['folder_files']=int(meta.get('folder_files',len(playlist['tracks'])))+len(new)
    return new


def _resume_playlist(initial, saved, request, *, allow_repeats, ffprobe):
    """Keep the frozen pool, including admitted reserves, across service errors.

    Fresh source probes supersede stale measurements, but never silently move a
    retained checkpoint to a new playlist. The analysis cache independently
    binds every record to the full content/model/engine fingerprint.
    """
    base=initial.get('programme') or {};meta=saved.get('programme') or {}
    if not base.get('automatic_selection'):
        if initial!=saved:
            raise ValueError('Retained programme work has another explicit playlist')
        return saved
    if not meta.get('automatic_selection') or any(meta.get(k)!=v for k,v in request.as_dict().items()):
        raise ValueError('Retained automatic programme has another duration request')
    if bool(meta.get('allow_repeats'))!=allow_repeats or saved['tracks'][:len(initial['tracks'])]!=initial['tracks']:
        raise ValueError('Retained automatic programme has another source pool or repeat policy')
    from .history import content_hash,track_key
    from .execution import current
    probes={str(Path(row['path']).resolve()):row for row in meta['source_probes']}
    fresh={str(Path(row['path']).resolve()):row for row in base['source_probes']}
    records=[]
    for track in saved['tracks']:
        path=Path(track['path']).resolve(strict=True);key=str(path)
        if key not in probes:
            raise ValueError('Retained programme lacks source probe: '+key)
        row=probes[key];digest=current().digest(path) if current() else content_hash(path)
        if key in fresh and fresh[key]['source_sha256']==digest:
            row.update(fresh[key])
        elif digest!=row['source_sha256']:
            duration,rate=_probe(path,ffprobe)
            row.update(duration_seconds=duration,sample_rate=rate,track_key=track_key(path),source_sha256=digest)
        records.append({**track,'source_sha256':digest})
    assert_unique_records(records)
    if not allow_repeats:
        assert_new_sources(records)
    return saved


def _source_identity(record):
    return record.get('provenance',{}).get('source_sha256') or record.get('source_sha256') or str(record['path'])


def assert_unique_records(records):
    from .history import track_key
    ids=[str(r['id']) for r in records];paths=[str(Path(r['path']).resolve()) for r in records]
    names=[track_key(p) for p in paths];identities=[_source_identity(r) for r in records]
    if len(set(ids))!=len(ids) or len(set(paths))!=len(paths) or len(set(names))!=len(names) or len(set(identities))!=len(identities):
        raise ValueError('Programme contains duplicate source identity, recording hash or normalized name')


def assert_new_sources(records):
    from .history import unseen_files,read_history
    assert_unique_records(records)
    files=[Path(r['path']).resolve(strict=True) for r in records]
    unseen,excluded=unseen_files(files)
    old=set(read_history()['sources']);conflicts=[r['id'] for r in records if _source_identity(r) in old]
    if len(unseen)!=len(files) or conflicts:
        raise RuntimeError(f'Selected music entered completed history during this programme: {excluded or conflicts}; no duplicate publication')


def _matches_primary_share(ids, request):
    share = request.get('primary_source_share')
    if share is None:
        return True
    expected = (len(ids) * share['percent'] + 50) // 100
    return len(set(ids).intersection(share['main_ids'])) == expected


def _pacing(times,request,*,measurement):
    if not times or any(not math.isfinite(t) for t in times):raise ValueError('Programme chapters must be finite and nonempty')
    count=len(times);normal=sum(180-.05<=t<=240+.05 for t in times);required=math.ceil(.8*count-1e-9)
    maximum_exceptions=request.get('max_chapter_exceptions')
    if maximum_exceptions is not None:required=max(required,count-maximum_exceptions)
    duration=sum(times);reason=[]
    if any(not math.isfinite(t) or not 120-.05<=t<=300+.05 for t in times):reason.append('chapter outside 2–5 minute limits')
    if normal<required:reason.append('ordinary chapter fraction/explicit maximum exceptional tracks not satisfied')
    if not request['minimum_seconds']<=duration<=request['maximum_seconds']:reason.append('duration outside requested approximate interval')
    if request.get('explicit_count') is not None and count!=request['explicit_count']:reason.append('explicit source count changed')
    return {'duration_seconds':duration,'minimum_seconds':request['minimum_seconds'],'maximum_seconds':request['maximum_seconds'],
            'track_count':count,'normal_count':normal,'minimum_normal_count':required,'normal_fraction':normal/count if count else 0.,
            'chapters_seconds':times,'measurement':measurement,'passed':not reason,'reason':'; '.join(reason)}


def require_predicted(plan,records,request):
    if not plan.get('sections'):raise ValueError('Approximate-duration programme requires complete native CUE/phase plan')
    from .playtime_policy import audit_playtime
    audit=_pacing([float(plan['sections'][k]['predicted_chapter_seconds']) for k in plan['order']],request,
                  measurement='predicted metadata CUE chapters')
    if not audit['passed']:raise ProgrammePacingError(audit)
    audit_playtime(plan,records)
    return audit


def require_actual(plan,records,rendered):
    """Before any master/publication, require actual samples and strict quota."""
    from .playtime_policy import audit_playtime
    if rendered.get('assembly_verification',{}).get('verified') is not True:
        raise RuntimeError('No verified complete assembly for approximate programme')
    tracks=rendered['tracks'];rate=rendered['sample_rate'];total=rendered['total_frames']
    if [track['id'] for track in tracks] != list(plan['order']):
        raise ValueError('Rendered programme changed the planned source order')
    if not _matches_primary_share([track['id'] for track in tracks], plan['programme_request']):
        raise ValueError('Rendered programme changed the required source-folder proportion')
    audit_playtime(plan,records,tracks=tracks,total_frames=total,sample_rate=rate)
    starts=[t['set_start_frame'] for t in tracks]+[total]
    audit=_pacing([(b-a)/rate for a,b in zip(starts,starts[1:])],plan['programme_request'],
                  measurement='actual rendered CUE frames')
    if not audit['passed']:raise ProgrammePacingError(audit)
    if abs(float(rendered.get('duration_seconds',total/rate))-total/rate)>1/rate:
        raise RuntimeError('Verified render duration disagrees with actual CUE frames')
    return audit


def _digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()


@lru_cache(maxsize=1)
def _engine_identity():
    # A new algorithm is a new physical context, not a forever ban from a
    # previous release. Include the relevant actual renderer implementations.
    root=Path(__file__).parent
    return _digest({name:hashlib.sha256((root/name).read_bytes()).hexdigest()
                    for name in ('render.py','sync.py','compact.py','mixing.py','recovery.py','playtime_policy.py',
                                 'native_onset_grid.py','native_onset_multiband.py','native_onset_references.py','source_clock.py',
                                 'native_control_recovery.py','kick_grid.py','attack_references.py','timing_safety.py',
                                 'native_body_timing.py','native_sample_timing.py',
                                 'attack_candidate.py','native_onset_blend.py','native_onset_estimate_witness.py',
                                 'percussion.py','transition_quality.py','programme.py','rolling_prefix.py',
                                 'zhilin_late.py','integrity.py','attack_preflight.py','attack_priority.py',
                                 'programme_balance.py',
                                 'difficult_mix.py','source_observability.py','rolling_stems.py',
                                 *(p.name for p in root.glob('attack_*.py')),
                                 *(p.name for p in root.glob('onset_*.py')),
                                 *(p.name for p in root.glob('pulse*.py')),
                                 *(p.name for p in root.glob('review*.py')))})


def _window_ids(order, pair):
    if pair is None:
        return order
    at = order.index(pair[0])
    return order[max(0, at-1):min(len(order), at+3)]


def _physical(plan,records,rate,pair=None):
    """Fingerprint source windows and geometry before transition decisions."""
    order=plan['order'];by_id={r['id']:r for r in records};sections=plan.get('sections',{})
    edges={(e['from'],e['to']):e for e in plan['edges']}
    def source(k):
        r=by_id[k];s=sections.get(k,{})
        return {'identity':_source_identity(r),'start_frame':round(float(s.get('start',0))*rate),
                'end_frame':round(float(s.get('end',0))*rate),'backend':r.get('rubberband_engine_override'),
                'profile':r.get('rubberband_profile_override'),'playback_intent':r.get('playback_intent'),
                'rhythm_evidence':_structural_context(r,rate),
                'timeline_edit':r.get('timeline_edit'), 'protected_ranges':r.get('protected_ranges'),
                'section':s,'cue_candidates':r.get('cue_candidates'),'vocal_stem':r.get('vocal_stem'),
                'key':r.get('key'),'duration':r.get('duration',r.get('duration_seconds'))}
    def edge(a,b):
        e=edges[a,b]
        return {'source_identities':[_source_identity(by_id[a]),_source_identity(by_id[b])],
                **{k:e[k] for k in ('overlap_bars','overlap_beats','transition_policy','cue_locks','handoff_windows','mid_energy_mode',
                    'automatic_overlap_width','control_points','source_subdivisions','phase_targets') if k in e}}
    ids=_window_ids(order,pair)
    return _digest({'engine':_engine_identity(),'sample_rate':rate,'style':plan.get('style'),
                    'mixing':plan.get('mixing_preferences'), 'sources':[source(k) for k in ids],
                    'native_fronts':plan.get('prefer_native_fronts'),
                    'clock_recovery':plan.get('allow_supported_native_clock_recovery'),
                    'tempo_reset':(plan.get('constraints') or {}).get('allow_tempo_reset'),
                    'edges':[edge(a,b) for a,b in zip(ids,ids[1:])],
                    'failed_pair':[_source_identity(by_id[k]) for k in pair] if pair else None})


def _trial_identity(plan, records, rate, pair=None):
    """Reusing a refusal also requires identical signal-affecting edge controls."""
    from .rolling_prefix import signal_edges
    ids = _window_ids(plan['order'], pair)
    edges = {(e['from'], e['to']): e for e in plan['edges']}
    return _digest({'window': _physical(plan, records, rate, pair),
                    'controls': signal_edges([edges[a, b] for a, b in zip(ids, ids[1:])])})


def _exhausted_opening(plan, journal, pair):
    """Only reuse a complete failed search confined to the same opening decks.

    The final alternative may have a different CUE or stretch profile. Recording
    only that last state would let a shuffle of the distant suffix replay the
    entire failed search. A different neighbour or local clock is a fresh trial.
    """
    opening = tuple(plan['order'][:3])
    attempts = journal.get('attempts') or []
    if (journal.get('status') != 'failed' or not attempts or opening[:2] != pair
            or (attempts[-1].get('from'), attempts[-1].get('to')) != pair
            or attempts[-1].get('selection')):
        return False
    local_edges = set(zip(opening, opening[1:]))
    for index, event in enumerate(attempts, 1):
        if event.get('attempt') != index or (event.get('from'), event.get('to')) not in local_edges:
            return False
        if index < len(attempts):
            selection = event.get('selection') or {}
            if (selection.get('changed_track') not in pair
                    or selection.get('boundary') not in ('start', 'end', 'backend_profile')):
                return False
    return True


def _exhausted_local_pair(plan, journal, pair):
    """Recognize a complete, isolated search even halfway through a set.

    A previous successful adjustment is independent only if it touched no
    incident deck. Never infer a refusal from an interrupted or interleaved
    search, missing ownership evidence, or a selection after the last error.
    """
    order = plan['order']
    incident = set(zip(order, order[1:]))
    attempts = journal.get('attempts')
    if (journal.get('status') != 'failed' or pair not in incident
            or not isinstance(attempts, list) or not attempts):
        return False
    start = order.index(pair[0])
    local = set(order[max(start-1, 0):start+3])
    started = False
    for i, step in enumerate(attempts, 1):
        if not isinstance(step, dict) or type(step.get('attempt')) is not int or step['attempt'] != i:
            return False
        edge = step.get('from'), step.get('to')
        choice = step.get('selection')
        if edge not in incident or (i == len(attempts)) != (choice is None):
            return False
        if choice is not None:
            if (not isinstance(choice, dict) or choice.get('timing_or_pitch_threshold_changed')
                    or choice.get('boundary') not in ('start', 'end', 'start,end', 'backend_profile')
                    or choice.get('changed_track') not in edge):
                return False
        if edge != pair:
            if started or choice is None or choice['changed_track'] in local:
                return False
            continue
        evidence = step.get('evidence')
        if not isinstance(evidence, dict) or evidence.get('failed_track') not in pair:
            return False
        started = True
    return started


def _recovery_states(plan,records,journal,failed_pair):
    """Replay persisted native *proposals* for exact refusal identity; retain
    only earlier choices with evidence of a later passing prefix for planning.
    """
    full=deepcopy(plan);anchor=deepcopy(plan);full_rows=deepcopy(records);anchor_rows=deepcopy(records)
    ids={r['id']:r for r in full_rows};anchor_ids={r['id']:r for r in anchor_rows}
    pos={(e['from'],e['to']):i for i,e in enumerate(plan['edges'])};failed=pos.get(failed_pair,-1)
    history=journal.get('attempts',[])
    def apply(target,rows,sel):
        key=sel.get('changed_track')
        if key not in rows:return
        if sel.get('boundary')=='backend_profile':rows[key]['rubberband_profile_override']=sel['profile']
        elif sel.get('new_section') and key in target['sections']:
            start,end=sel['new_section'];target['sections'][key]['start'],target['sections'][key]['end']=start,end
            for edge in target['edges']:
                if edge['from']==key:edge.setdefault('cue_locks',{})['outgoing_end_seconds']=end
                if edge['to']==key:edge.setdefault('cue_locks',{})['incoming_start_seconds']=start
    for i,item in enumerate(history):
        sel=item.get('selection') or {};pair=(item.get('from'),item.get('to'));p=pos.get(pair,-1)
        apply(full,ids,sel)
        if 0<=p<failed and any(pos.get((later.get('from'),later.get('to')),-1)>p for later in history[i+1:]):
            apply(anchor,anchor_ids,sel)
    anchor['_programme_retained_profiles']={r['id']:r['rubberband_profile_override'] for r in anchor_rows if r.get('rubberband_profile_override') is not None}
    return full,full_rows,anchor,anchor_rows


@dataclass
class _Proposal:
    ids: tuple
    order: tuple | None = None
    avoid: tuple = ()
    prefix: tuple = ()
    anchor: dict | None = None
    retention: str = 'all'
    reason: str = 'initial selection'
    chapter_target: float | None = None

    def key(self):
        # Geometry anchors are part of physical identity later. Distinguish
        # metadata proposals by retained coordinates, incident lengths and
        # profile/context; a different previous adjacency changes constraints.
        anchor=self.anchor or {};bounds=tuple((k,s.get('start'),s.get('end')) for k,s in sorted(anchor.get('sections',{}).items()))
        edges=tuple((e['from'],e['to'],e.get('overlap_bars'),e.get('overlap_beats'))for e in anchor.get('edges',[]))
        profiles=_digest(anchor.get('_programme_retained_profiles',{}))
        return (tuple(sorted(self.ids)),self.order,self.avoid,self.prefix,self.retention,bounds,edges,profiles,self.chapter_target)


def _locks(args,playlist):
    from .storage import read_json
    pairs=[]
    if args.transition_overrides:
        values=read_json(args.transition_overrides)
        if not isinstance(values,list):raise ValueError('Transition locks must be an array')
        pairs=[(p['from'],p['to']) for p in values]
    required=set(k for pair in pairs for k in pair)
    required.update(x for x in (args.first,args.last) if x is not None)
    required.update(t['id'] for t in playlist['tracks'] if t.get('protected_ranges') or t.get('playback_intent'))
    if getattr(args,'grid_json',None):required.update(read_json(args.grid_json))
    fixed=read_json(args.fixed_order) if args.fixed_order else None
    if fixed is not None and args.mode!='fixed':raise ValueError('Explicit fixed order requires --mode fixed')
    return tuple(pairs),required,fixed


def _programme_settings(args,playlist,records,request):
    by_id={r['id']:r for r in records};meta=playlist.get('programme') or {}
    automatic=meta.get('automatic_selection') is True
    primary=tuple(meta.get('primary_ids',())) if automatic else tuple(r['id'] for r in records)
    reserve=set(meta.get('reserve_ids',())) if automatic else set()
    if automatic and (set(primary)&reserve or set(primary)|reserve!=set(by_id) or len(primary)!=len(set(primary))):
        raise ValueError('Automatic programme manifest must partition unique primary and reserve identities')
    if automatic and abs(float(meta.get('target_seconds',0))-request.target_seconds)>.001:
        raise ValueError('Automatic manifest duration request changed')
    if automatic and bool(meta.get('allow_repeats'))!=bool(getattr(args,'allow_repeats',False)):
        raise ValueError('Automatic repeat allowance must match the explicit request')
    user_pairs,required,fixed=_locks(args,playlist)
    if not automatic:required.update(by_id)
    if fixed is not None:
        if set(fixed)!=set(primary) or len(fixed)!=len(primary):raise ValueError('Explicit order must retain every specified primary source')
        primary=tuple(fixed);required.update(primary)
    if args.mode=='fixed':required.update(primary)
    if not required<=set(primary):raise ValueError('A user-fixed source is absent from the primary programme')
    if request.count is not None and len(primary)!=request.count:raise ValueError('Explicit source count and selected primary list disagree')
    request_data={**request.as_dict(),'automatic_selection':automatic,'allow_repeats':bool(meta.get('allow_repeats') if automatic else getattr(args,'allow_repeats',False)),
                  'explicit_count':request.count,'required_ids':sorted(required),'required_edges':[list(x) for x in user_pairs],
                  'fixed_order':list(primary) if args.mode=='fixed' else None,
                  'adaptive_chapter_target':automatic and getattr(args,'track_play_seconds',None) is None and request.chapter_seconds==210.}
    share = meta.get('primary_source_share') if automatic else None
    if share is not None:
        if not isinstance(share, dict):
            raise ValueError('Invalid primary source proportion in programme manifest')
        percent, main_ids = share.get('percent'), share.get('main_ids')
        if (type(percent) is not int or not 1 <= percent <= 99 or not isinstance(main_ids, list)
                or not all(isinstance(k, str) for k in main_ids) or len(set(main_ids)) != len(main_ids)
                or not set(main_ids) <= set(by_id)):
            raise ValueError('Invalid primary source proportion in programme manifest')
        request_data['primary_source_share'] = {'percent': percent, 'main_ids': sorted(set(main_ids))}
        if not _matches_primary_share(primary, request_data):
            raise ValueError('Initial programme violates the selected source proportion')
    if not automatic:request_data['reserve_count']=0
    return primary,required,user_pairs,request_data


def _native_capacity(record):
    return min(240.,float(record.get('duration',record.get('duration_seconds',0))))


def _structural_context(record, rate):
    """The exact source and stock window evidence, scoped to this engine/rate."""
    evidence={key:record.get(key) for key in ('bpm','beats','downbeats','meter','grid','grid_status','grid_confidence','native_onset_grid')}
    return _digest({'engine':_engine_identity(),'rate':rate,'source':_source_identity(record),'grid':evidence})


def _capacity_context(records, settings, rate, args):
    root=Path(__file__).parent
    code={name:hashlib.sha256((root/name).read_bytes()).hexdigest()
          for name in ('programme_capacity.py','rhythm.py','compact.py','render.py','sync.py','native_onset_grid.py','native_onset_multiband.py','source_clock.py')}
    sources=[{'id':r['id'],'context':_structural_context(r,rate),
              'duration':r.get('duration',r.get('duration_seconds'))} for r in sorted(records,key=lambda r:r['id'])]
    return _digest({'code':code,'request':settings,'sources':sources,'rate':rate,
        'tempo_ratio':1+float(getattr(args,'sync_max_change',.4)),
        'first':getattr(args,'first',None),'last':getattr(args,'last',None)})


def _proposals_after(proposal,plan,records,by_id,required,user_pairs,request,*,failure_pair=None,
                     failure_owner=None,pacing=None,failed_order=None,unsupported=(),pacing_history=None):
    """Bounded distinct routes: preserve old boundaries first, then release
    affected roles only; replace optional slots with unused reserves, never
    truncate a failing programme to fit the retry loop.
    """
    current=tuple(plan['order']) if plan else tuple(failed_order or proposal.order or proposal.ids)
    actual_pair=tuple(failure_pair or ())
    fixed=request['fixed_order'] is not None
    if fixed:return []
    optional=[k for k in current if k not in required]
    missing=sorted((k for k in by_id if k not in current and k not in unsupported),key=lambda k:(-_native_capacity(by_id[k]),k))
    prefix=()
    if len(actual_pair)==2 and actual_pair[0] in current and actual_pair[1] in current:
        at=current.index(actual_pair[0]);prefix=current[:max(0,at-1)]
    avoid=(actual_pair,) if len(actual_pair)==2 and actual_pair not in user_pairs else ()
    result=[]
    def add(ids,order=None,avoid=avoid,prefix=prefix,reason='reroute',anchor=plan,chapter_target=proposal.chapter_target):
        ids=tuple(ids);selected=set(ids)
        filtered=tuple(pair for pair in avoid if set(pair)<=selected and pair not in user_pairs)
        kept=tuple(k for k in prefix if k in selected)
        # A local reorder proposal with exact retained boundaries is tried
        # before relaxing only boundaries whose incident source changed.
        for retention in ('all','unchanged') if anchor else ('all',):
            result.append(_Proposal(ids,tuple(order) if order else None,filtered,kept,anchor,retention,reason,chapter_target))
    blocked=[k for k in optional if k in unsupported]
    def balanced(*, times=None):
        from .programme_balance import balanced_proposals
        for ids in balanced_proposals(current,by_id,missing,required,request,
                                      blocked=blocked,times=times,past=pacing_history):
            target=proposal.chapter_target
            if len(ids)<len(current) and request.get('adaptive_chapter_target'):
                target=min(240.,max(180.,round(request['target_seconds']/len(ids)/5)*5.))
            # Try existing geometry before releasing incident boundaries.
            # A rejected plan with no audio approval can then be replanned.
            add(ids,order=ids if plan else None,prefix=(),chapter_target=target,
                reason='quota-preserving replacement at affected chapters')
            if plan and not plan.get('_programme_retained_profiles'):
                add(ids,prefix=(),anchor=None,chapter_target=target,
                    reason='quota-preserving fresh metadata route')
    if blocked:
        balanced()
        # A stock source with no automatic window at any permitted length
        # cannot benefit from another partner. Replace proven failures first.
        replace_count=min(len(blocked),len(missing))
        if replace_count and (replace_count==len(blocked) or request['explicit_count'] is None):
            for i in range(len(missing)-replace_count+1):
                replacements=dict(zip(blocked,missing[i:i+replace_count]))
                ids=tuple(replacements.get(k,k) for k in current if k not in blocked or k in replacements)
                if len(ids)*240<request['minimum_seconds'] and len(ids)<len(current):continue
                target=(min(240.,max(180.,round(request['target_seconds']/len(ids)/5)*5.))
                        if len(ids)<len(current) and request.get('adaptive_chapter_target') else proposal.chapter_target)
                add(ids,prefix=(),anchor=None,chapter_target=target,
                    reason='replace source with no supported stock automatic SYNC window')
        remaining=tuple(k for k in current if k not in blocked)
        if request['explicit_count'] is None and len(remaining)*240>=request['minimum_seconds'] and len(remaining)>=2:
            target=(min(240.,max(180.,round(request['target_seconds']/len(remaining)/5)*5.))
                    if request.get('adaptive_chapter_target') else proposal.chapter_target)
            add(remaining,prefix=(),anchor=None,chapter_target=target,reason='omit structurally unsupported optional slots within approximate duration capacity')
        return result
    chapter_times = None
    if not actual_pair and plan and pacing:
        chapter_times = pacing.get('chapters_seconds') or [plan['sections'][k]['predicted_chapter_seconds'] for k in current]
        by_chapter = dict(zip(current, chapter_times))
        balanced(times=by_chapter)
        outside = sorted((k for k in optional if not 180-.05<=by_chapter[k]<=240+.05),
                         key=lambda k:(-max(0.,180-by_chapter[k],by_chapter[k]-240),_native_capacity(by_id[k]),k))
        if request.get('adaptive_chapter_target'):
            base=proposal.chapter_target or request['chapter_target_seconds']
            delta=request['target_seconds']-sum(chapter_times)
            adjusted=min(240.,max(180.,round((base+delta/len(current))/5)*5.))
            if request['explicit_count'] is None and outside:
                # Counts derived from the requested programme, rather than a
                # global retry budget. A fresh plan may play remaining sources
                # longer; its strict chapter and actual duration gates decide.
                near_target_count=max(2,math.ceil(request['target_seconds']/240))
                remove=min(len(outside),max(0,len(current)-near_target_count))
                # Prefer the centre of the viable count interval. It keeps
                # ordinary targets away from the 240-second ceiling while
                # dropping several proven chapter-length problems early.
                center=len(current)-remove/2
                omissions=sorted(range(1,remove+1),key=lambda n:(abs(len(current)-n-center),-n))
                for n in omissions:
                    discarded=set(outside[:n]);ids=tuple(k for k in current if k not in discarded)
                    target=min(240.,max(180.,round(request['target_seconds']/len(ids)/5)*5.))
                    count=min(len(outside)-n,len(missing))
                    if count:
                        replacement=dict(zip(outside[n:n+count],missing[:count]))
                        add(tuple(replacement.get(k,k) for k in ids),prefix=(),anchor=None,chapter_target=target,
                            reason='alternative automatic count with combined chapter replacements')
                    add(ids,prefix=(),anchor=None,chapter_target=target,
                        reason='alternative automatic count omitting incompatible chapter lengths')
        if len(outside)>1 and missing:
            count=min(len(outside),len(missing))
            replacement=dict(zip(outside[:count],missing[:count]))
            # No audio was accepted for a rejected metadata pacing plan. A
            # fresh multi-source route can recover several short chapters in
            # one calculation instead of walking many single substitutions.
            add(tuple(replacement.get(k,k) for k in current),prefix=(),anchor=None,
                reason='global programme replan replacing several out-of-range chapters')
        if request.get('adaptive_chapter_target') and adjusted!=base:
            add(current,prefix=(),anchor=None,chapter_target=adjusted,
                reason='adaptive ordinary chapter target for approximate duration')
    if len(actual_pair)==2:
        if avoid:
            # Prefer a new neighbour over alternating between two exhausted
            # openings. Keep the original single-edge alternatives available:
            # a different adjacent window may still make either pair valid.
            if current[:2] == actual_pair and proposal.avoid and actual_pair not in proposal.avoid:
                previous = tuple(edge for edge in proposal.avoid if edge[1] == actual_pair[1])
                if previous:
                    add(current, avoid=(*previous, actual_pair),
                        reason='try another incoming context after repeated opening refusals')
            add(current,reason='same-source suffix reordering after finite pair refusal')
            if prefix:add(current,prefix=(),reason='same-source global reordering')
        else:
            # A user-required failed edge cannot be forbidden. Change one
            # incident *unlocked* neighbour context, not the locked edge.
            a,b=actual_pair;at=current.index(a);adj=[]
            if at:adj.append((current[at-1],a))
            if at+2<len(current):adj.append((b,current[at+2]))
            for pair in adj:
                if pair not in user_pairs:add(current,avoid=(pair,),prefix=(),reason='reorder neighbouring context of locked pair')
    elif plan and pacing:
        # A pacing failure does not establish a bad recording. Try another
        # adjacency near a short chapter even when every supplied source is
        # explicitly required, changing no membership or explicit lock.
        chapter_times=chapter_times or pacing.get('chapters_seconds') or [plan['sections'][k]['predicted_chapter_seconds'] for k in current]
        ranking=sorted(range(len(current)),key=lambda i:(-abs(chapter_times[i]-210.),i))[:2]
        for i in ranking:
            incident=[]
            if i:incident.append((current[i-1],current[i]))
            if i+1<len(current):incident.append((current[i],current[i+1]))
            for pair in incident:
                if pair not in user_pairs:add(current,avoid=(pair,),prefix=(),reason='same-source reordering for strict chapter pacing')
    # Rank replacement owners without declaring either deck globally unusable.
    if actual_pair:
        targets=[k for k in actual_pair if k in optional]
        targets.sort(key=lambda k:(k!=failure_owner,_native_capacity(by_id[k]),k))
    elif chapter_times is not None:
        targets=(outside + [k for k in sorted(optional,key=lambda k:(_native_capacity(by_id[k]),k)) if k not in outside])[:3]
    else:
        targets=sorted(optional,key=lambda k:(k!=failure_owner,_native_capacity(by_id[k]),k))[:3]
    for target in targets:
        for reserve in missing:
            ids=tuple(reserve if k==target else k for k in current)
            add(ids,order=ids,prefix=(),reason=f'optional context replacement {target} → reserve {reserve}')
            add(ids,prefix=tuple(k for k in prefix if k!=target),reason=f'global programme replan with reserve {reserve} instead of {target}')
    # Add a new slot only when actual/predicted shortfall is evidenced, and
    # only for approximate automatic count; the target and strict 80% stay.
    if pacing and pacing.get('duration_seconds',request['target_seconds'])<request['minimum_seconds'] and request['explicit_count'] is None:
        for reserve in missing[:max(2,request['reserve_count'])]:
            add(current+(reserve,),prefix=(),reason=f'add unused slot {reserve} to satisfy duration')
    if pacing and plan and request['automatic_selection'] and request['explicit_count'] is None:
        chapter_times=pacing.get('chapters_seconds') or [plan['sections'][k]['predicted_chapter_seconds'] for k in current]
        total=sum(chapter_times)
        # An approximate count is not locked. A single optional omission is
        # considered ONLY if the metadata already shows the programme remains
        # inside/above its minimum duration, never as a cascade below target.
        for k,t in sorted(zip(current,chapter_times),key=lambda item:(item[1],item[0])):
            if k in optional and total-t>=request['minimum_seconds'] and (not 180-.05<=t<=240+.05 or total>request['maximum_seconds']):
                add(tuple(x for x in current if x!=k),prefix=(),reason=f'optional chapter {k} omission while preserving target duration')
                break
    if not actual_pair and not targets:
        return result
    return result


def _prioritize_local(options, plan, by_id, required, user_pairs, settings,
                      folders, past, owner, pair):
    """Prefer a compatible same-folder reserve without banning recordings."""
    order = tuple(plan['order'])
    if (not settings.get('automatic_selection') or settings.get('fixed_order') is not None
            or owner in required or owner not in folders or owner not in pair
            or pair in user_pairs or pair not in tuple(zip(order, order[1:]))):
        return options
    pos = order.index(owner)
    neighbours = [k for k in order[max(0, pos-1):pos+2] if k != owner]

    def distance(k):
        try:
            speed = float(by_id[k]['bpm'])
            rates = [float(by_id[n]['bpm']) for n in neighbours]
            if not all(math.isfinite(bpm) and bpm > 0 for bpm in [speed, *rates]):
                return math.inf
            return max(abs(math.log(speed / bpm)) for bpm in rates)
        except (ValueError, KeyError, TypeError):
            return math.inf

    def rank(option):
        seq = option.order
        if (not seq or len(seq) != len(order) or option.retention not in ('all', 'unchanged')
                or seq[:pos] != order[:pos] or seq[pos+1:] != order[pos+1:]):
            return (2,)
        k = seq[pos]
        if k in order or folders.get(k) != folders[owner] or not _matches_primary_share(seq, settings):
            return (2,)
        return (0 if option.retention == 'all' else 1, past.get(k, 0),
                distance(k), -_native_capacity(by_id[k]))

    choices = sorted(options, key=rank)
    # After separate failed contexts an optional recording may be left out
    # only in an automatic, approximate count. A new complete plan must
    # still pass the original metadata and rendered CUE gates.
    if (past.get(owner, 0) >= 2 and settings.get('explicit_count') is None
            and len(order) > 2 and owner not in {k for edge in user_pairs for k in edge}):
        reduced = order[:pos]+order[pos+1:]
        times = [plan.get('sections', {}).get(k, {}).get('predicted_chapter_seconds') for k in reduced]
        if (all(isinstance(t, (int, float)) and math.isfinite(t) for t in times)
                and _matches_primary_share(reduced, settings)
                and _pacing(times, settings, measurement='optional omission estimate')['passed']):
            choices.insert(0, _Proposal(reduced, order=reduced, anchor=plan,
                                       reason='retain neighbouring boundaries after repeated local refusals'))
    return choices


def _route_controls(args,proposal,user_pairs):
    required=list(user_pairs)
    for pair in zip(proposal.prefix,proposal.prefix[1:]):
        if pair not in required:required.append(pair)
    # Existing shared-clock cap is the complete endpoint tempo ratio, not
    # the planner's harmonic-mean per-deck stretch limit.
    cap=float(getattr(args,'sync_max_change',.4));ramp=cap/(2+cap)
    if args.tempo_ramp_max_change is not None:ramp=min(ramp,args.tempo_ramp_max_change)
    if args.max_tempo_change>ramp:raise ValueError('Planner tempo limit exceeds the retained actual shared-SYNC cap')
    return {'mode':'fixed' if proposal.order else 'auto','fixed_order':list(proposal.order) if proposal.order else None,
            'first_id':args.first or (proposal.prefix[0] if proposal.prefix and not proposal.order else None),
            'last_id':args.last,'tempo_ramp_max_change':ramp,'allow_tempo_reset':False,
            'required_edges':required,'forbidden_edges':list(proposal.avoid),
            'anchor_plan':proposal.anchor,'retention':proposal.retention}


def retained_geometry(result,route):
    """Apply earlier automatic geometry after the stock route is chosen.

    Retain existing overlap lengths on unchanged edges. Attempt all existing
    source boundaries first, then release only the affected incident roles.
    These are search constraints, never explicit user locks.
    """
    anchor=route.get('anchor_plan')
    if not anchor:return None
    old=anchor['order'];new=result['order'];old_edges={(e['from'],e['to']):e for e in anchor['edges']}
    for e in result['edges']:
        pair=(e['from'],e['to']);previous=old_edges.get(pair)
        if previous and 'overlap_bars' not in e and 'overlap_beats' not in e:
            if previous.get('overlap_bars') is not None:e['overlap_bars']=previous['overlap_bars']
    ranges={}
    for i,k in enumerate(new):
        if k not in anchor.get('sections',{}):continue
        j=old.index(k);s=anchor['sections'][k];limit={}
        head_same=(old[j-1] if j else None)==(new[i-1] if i else None)
        tail_same=(old[j+1] if j+1<len(old) else None)==(new[i+1] if i+1<len(new) else None)
        if route['retention']=='all' or head_same or s.get('locked_start'):limit['start_choices']=[s['start']]
        if route['retention']=='all' or tail_same or s.get('locked_end'):limit['end_choices']=[s['end']]
        if limit:ranges[k]=limit
    return ranges


def _retain_profiles(anchor,plan,records):
    """Retain successful temporary backend profiles only in unchanged deck contexts."""
    if not anchor:return
    old=anchor['order'];new=plan['order'];profiles=anchor.get('_programme_retained_profiles',{})
    old_edges={(e['from'],e['to']):(e.get('overlap_bars'),e.get('overlap_beats'))for e in anchor['edges']}
    new_edges={(e['from'],e['to']):(e.get('overlap_bars'),e.get('overlap_beats'))for e in plan['edges']}
    for r in records:
        k=r['id']
        if k not in profiles or k not in old or r.get('rubberband_profile_override') is not None:continue
        i=old.index(k);j=new.index(k)
        previous=(old[i-1] if i else None,old[i+1] if i+1<len(old) else None)
        following=(new[j-1] if j else None,new[j+1] if j+1<len(new) else None)
        if previous!=following:continue
        incident=[p for p in ((previous[0],k),(k,previous[1])) if None not in p]
        if any(old_edges.get(p)!=new_edges.get(p) for p in incident):continue
        if any(anchor['sections'][k][b]!=plan['sections'][k][b] for b in ('start','end')):continue
        r['rubberband_profile_override']=profiles[k]


def _initial_proposal(args, primary, records, playlist):
    seed = (playlist.get('programme') or {}).get('recovery_seed')
    if seed is None or args.mode == 'fixed':
        return _Proposal(primary, primary if args.mode == 'fixed' else None)

    anchor = seed['anchor']
    ordered = tuple(anchor['order'])
    sources = {r['id']: _source_identity(r) for r in records}
    if not ordered or len(set(ordered)) != len(ordered) or not set(ordered) <= set(primary):
        raise ValueError('Retained automatic route does not match the selected sources')
    if {key: sources[key] for key in ordered} != seed['source_sha256']:
        raise ValueError('A source in the retained automatic route changed')
    if [(e['from'], e['to']) for e in anchor['edges']] != list(zip(ordered, ordered[1:])):
        raise ValueError('Retained automatic route has inconsistent adjacent edges')
    if len(ordered) == len(primary):
        return _Proposal(primary, order=ordered, anchor=anchor, reason='retry retained complete automatic route')
    return _Proposal(primary, prefix=ordered, anchor=anchor, retention='unchanged',
                     reason='retain previously checked automatic opening')


def _work_root(work):
    import tempfile
    from .storage_budget import validate_storage_path
    base=Path(work)/'programme';validate_storage_path(base);base.mkdir(parents=True,exist_ok=True)
    return Path(tempfile.mkdtemp(prefix='run-',dir=base))


def recover_programme(args,records,playlist,request,*,planner,renderer,prepare,grow=None,report_path=None):
    """Finite pure orchestration; injected stage callables also enable tests.

    The production wrapper uses the released CLI planner/renderer. `renderer`
    must return the verified manifest or raise; no partial manifest is success.
    """
    from .planner import RouteInfeasible
    from .compact import CompactRouteRefusal
    from .render import RenderError
    from .transition_quality import TransitionFailure
    from .playtime_policy import PlaytimeRefusal
    from .render_index import RenderSearchBudgetExceeded
    from .storage import write_json,read_json
    assert_unique_records(records);by_id={r['id']:deepcopy(r) for r in records}
    primary,required,user_pairs,settings=_programme_settings(args,playlist,records,request)
    # One refreshed history snapshot for the immutable initially analyzed
    # pool, not another full ready-folder import for every metadata proposal.
    # Dynamic reserves are freshly checked at admission; render rechecks the
    # finally selected sources immediately before actual publication.
    if settings['automatic_selection'] and not settings['allow_repeats']:assert_new_sources(records)
    rate=int(args.sample_rate);started=time.perf_counter();root=Path(getattr(args,'_programme_work_root',None) or _work_root(args.work))
    from .storage_budget import validate_storage_path
    validate_storage_path(root);root.mkdir(parents=True,exist_ok=True)
    report={'schema_version':1,'request':settings,'candidate_pool_count':len(records),
            'candidate_pool':[{'id':r['id'],'path':r['path'],'source_identity':_source_identity(r),
                               'native_duration_seconds':r.get('duration',r.get('duration_seconds'))} for r in records],
            'initial_primary_ids':list(primary),'available_reserve_count':len(records)-len(primary),'events':[],
            'audio_attempts':0,'proposal_attempts':0,'best_prediction':None,'status':'searching'}
    refused_contexts=set();refused_programmes=set();structural_contexts=set();refused_metadata=set()
    pacing_history={};expanded_metadata=set()
    refusal_counts={}
    folders = {row['id']: row['folder'] for row in
               (playlist.get('programme') or {}).get('source_probes', ())
               if row.get('id') and row.get('folder')}
    event_path=None;prior=None
    if report_path:
        validate_storage_path(report_path)
        event_path=Path(report_path).with_suffix('.events.jsonl');validate_storage_path(event_path)
        event_path.parent.mkdir(parents=True,exist_ok=True)
        from .reporting import archive_existing_report
        if event_path.exists():archive_existing_report(event_path)
        if Path(report_path).is_file():
            prior=read_json(report_path)
            archive_existing_report(Path(report_path))
            refused_contexts.update(prior.get('refused_contexts',[]));refused_programmes.update(prior.get('refused_programmes',[]))
            structural_contexts.update(prior.get('structural_contexts',[]))
            refused_metadata.update(prior.get('refused_metadata',[]))
            # Source IDs alone are local to one manifest. Carry over ranking
            # evidence only for the exact recording. Never blacklist it.
            history_by_source=prior.get('pacing_refusals_by_source') or {}
            prior_counts = prior.get('local_refusals_by_source') or {}
            for k, row in by_id.items():
                n = prior_counts.get(_source_identity(row))
                if type(n) is int and n > 0:
                    refusal_counts[k] = n
            pacing_history.update({k:history_by_source[_source_identity(row)] for k,row in by_id.items()
                                   if _source_identity(row) in history_by_source})
            report['prior_refusals_retained']=len(refused_contexts)+len(refused_programmes)
    def structurally_unsupported():
        if not settings['automatic_selection'] or not structural_contexts:return set()
        return {k for k in by_id if k not in required and _structural_context(by_id[k],rate) in structural_contexts}
    unsupported=structurally_unsupported()
    def note(**details):
        event=dict(elapsed_seconds=time.perf_counter()-started,**details);report['events'].append(event)
        report['refused_contexts']=sorted(refused_contexts);report['refused_programmes']=sorted(refused_programmes)
        report['structural_contexts']=sorted(structural_contexts);report['structurally_unsupported_ids']=sorted(unsupported)
        report['refused_metadata']=sorted(refused_metadata)
        report['local_refusals_by_source']={_source_identity(by_id[k]):n for k,n in refusal_counts.items()}
        report['pacing_refusals_by_source']={_source_identity(by_id[k]):n for k,n in pacing_history.items()}
        if event_path:
            with event_path.open('a',encoding='utf8') as stream:stream.write(json.dumps(event,ensure_ascii=False,allow_nan=False)+'\n')
        # Audio refusals/debt, new reserve batches and terminal states are
        # durable checkpoints; metadata proposals use the append-only journal.
        if report_path and (len(report['events'])==1 or details.get('stage') in (
            'finite_musical_refusal','actual_pacing_refusal','structural_source_refusal','local_budget_context_exhausted',
            'programme_budget_failure','service_failure','unclassified_render_failure','reserve_batch_expanded',
            'structural_capacity_exhausted','verified','exhausted')):
            write_json(report_path,report)
    def complete_capacity_pool():
        if not settings['automatic_selection']:return False
        meta=playlist.get('programme') or {}
        return (not meta.get('remaining_paths') and {t['id'] for t in playlist['tracks']}==set(by_id)
                and not any('unreadable' in e.get('reason','') or 'unavailable' in e.get('reason','')
                            for e in meta.get('excluded_metadata_sources',[])))
    if prior and (prior.get('capacity') or {}).get('proved_shortage') and complete_capacity_pool():
        proof_key=_capacity_context(list(by_id.values()),settings,rate,args)
        if prior.get('capacity_input_signature')==proof_key:
            report.update(capacity=prior['capacity'],capacity_input_signature=proof_key,status='capacity_exhausted')
            note(stage='structural_capacity_exhausted',capacity=report['capacity'],reused_exact_proof=True)
            raise ProgrammeCapacityExhausted(report)
    first=_initial_proposal(args, primary, records, playlist)
    queue=deque([first]);enqueued={first.key()};seen_requests=set();seen_physical=set();prepared={}
    capacity_profiles={};capacity_signature=None
    def check_capacity(plan):
        nonlocal capacity_signature
        if not settings['automatic_selection'] or not plan:
            return
        capacity_profiles.update(plan.get('rhythm_profiles') or {})
        if not complete_capacity_pool():return
        # Reassess only when exact source/profile evidence grows.
        signature=(tuple(sorted(by_id)),tuple(sorted(capacity_profiles)))
        if signature==capacity_signature:return
        capacity_signature=signature
        from .programme_capacity import assess_capacity
        result=assess_capacity(list(by_id.values()),capacity_profiles,settings,
            pool_complete=True,expected_pool_size=len(playlist['tracks']),sample_rate=rate,
            tempo_ratio=1+float(getattr(args,'sync_max_change',.4)),
            custom_geometry=bool(getattr(args,'transition_overrides',None) or any(r.get('playback_intent') for r in by_id.values())),
            long_play=bool(getattr(args,'long_play',False)),first_id=getattr(args,'first',None),last_id=getattr(args,'last',None))
        report['capacity']=result.as_dict()
        if result.proved_shortage:
            report['capacity_input_signature']=_capacity_context(list(by_id.values()),settings,rate,args)
            report['status']='capacity_exhausted'
            note(stage='structural_capacity_exhausted',capacity=report['capacity'])
            raise ProgrammeCapacityExhausted(report)
    # No global attempt-count cutoff: the finite folder backlog, stable
    # source identities, deterministic proposal domain and exact-context
    # deduplication bound the search. Native per-context limits stay active.
    last_search=None
    def next_options(proposal,plan,rows,*,pair=None,owner=None,audit=None,failed_order=None):
        nonlocal last_search
        last_search=(proposal,plan,rows,pair,owner,audit,failed_order)
        options = _proposals_after(proposal,plan,rows,by_id,required,user_pairs,settings,
                                failure_pair=pair,failure_owner=owner,pacing=audit,failed_order=failed_order,
                                unsupported=unsupported,pacing_history=pacing_history)
        if plan and pair and owner and not audit and owner in folders:
            return _prioritize_local(options, plan, by_id, required, user_pairs,
                                     settings, folders, refusal_counts, owner, pair)
        return options
    def enqueue(proposals,*,front=False):
        additions=[]
        for item in proposals:
            if not _matches_primary_share(item.ids, settings):
                continue
            key=item.key()
            if key in seen_requests or key in enqueued or unsupported.intersection(item.ids):continue
            enqueued.add(key);additions.append(item)
        if front:queue.extendleft(reversed(additions))
        else:queue.extend(additions)
    def admit_reserves():
        if not grow or not settings['automatic_selection'] or settings['fixed_order'] is not None:
            return False
        extras=grow(list(by_id.values()))
        if not extras:return False
        assert_unique_records([*by_id.values(),*extras]);by_id.update({r['id']:deepcopy(r) for r in extras})
        unsupported.update(structurally_unsupported())
        report['candidate_pool_count']=len(by_id);report['available_reserve_count']=len(by_id)-len(primary)
        report['candidate_pool'].extend({'id':r['id'],'path':r['path'],'source_identity':_source_identity(r),
            'native_duration_seconds':r.get('duration',r.get('duration_seconds'))} for r in extras)
        note(stage='reserve_batch_expanded',new_ids=[r['id'] for r in extras],remaining_folder_sources=len(playlist.get('programme',{}).get('remaining_paths',[])))
        return True
    while True:
        if not queue:
            if not last_search or not admit_reserves():break
            previous,anchor,rows,pair,owner,audit,failed_order=last_search
            enqueue(next_options(previous,anchor,rows,pair=pair,owner=owner,audit=audit,failed_order=failed_order))
            if not queue:continue
        proposal=queue.popleft();key=proposal.key();enqueued.discard(key)
        if key in seen_requests:continue
        if unsupported.intersection(proposal.ids):
            # A restored or newly proven structural refusal invalidates a
            # queued membership before invoking the planner, not its partner.
            seen_requests.add(key)
            enqueue(next_options(proposal,None,None),front=True)
            continue
        seen_requests.add(key);report['proposal_attempts']+=1
        attempt=report['proposal_attempts'];attempt_work=root/f'attempt-{attempt:03}'
        validate_storage_path(attempt_work);attempt_work.mkdir(exist_ok=False)
        trial=copy(args);trial.work=str(attempt_work);trial_rows=[deepcopy(by_id[k]) for k in proposal.ids]
        trial._defer_programme_plan_write=True
        # Rank legal chapter lengths by the exact same floor used by
        # _pacing. The generic short-edit planner otherwise prefers some
        # 60-119 s chapters that can never reach programme acceptance.
        trial._programme_chapter_floor=settings['chapter_range_seconds'][0]-.05
        if proposal.chapter_target is not None:trial.track_play_seconds=proposal.chapter_target
        plan=None;begin=time.perf_counter()
        try:
            plan=planner(trial,trial_rows,route=_route_controls(args,proposal,user_pairs))
            plan['programme_request']=deepcopy(settings)
            _retain_profiles(proposal.anchor,plan,trial_rows)
            if not required<=set(plan['order']) or len(set(plan['order']))!=len(plan['order']) or set(plan['order'])!=set(proposal.ids):
                raise RuntimeError('Programme planner changed explicit selected source identity')
            if any(pair not in set(zip(plan['order'],plan['order'][1:])) for pair in user_pairs):raise RuntimeError('Programme planner lost explicit transition lock')
            pacing=require_predicted(plan,trial_rows,settings)
        except (RouteInfeasible,PlaytimeRefusal,ProgrammePacingError,CompactRouteRefusal) as error:
            # Only typed musical metadata refusals advance this search; unknown
            # errors, storage, model or service failures never reject sources.
            audit=getattr(error,'audit',None)
            sources=getattr(error,'source_ids',());pair=getattr(error,'pair',None);owner=sources[0] if sources else None
            failed_order=getattr(error,'proposed_order',None)
            proven=(set(getattr(error,'unsupported_auto_sources',())) & set(proposal.ids)) - required if settings['automatic_selection'] else set()
            if proven:
                structural_contexts.update(_structural_context(by_id[k],rate) for k in proven)
                unsupported.update(proven)
                note(stage='structural_source_refusal',attempt=attempt,reason=str(error),proposal=proposal.reason,
                     ids=list(proposal.ids),pair=pair,failed_sources=sorted(proven),
                     tested_auto_overlap_bars=[32,16,8],planning_seconds=time.perf_counter()-begin)
                enqueue(next_options(proposal,plan,trial_rows,pair=pair,owner=owner,failed_order=failed_order),front=True)
                continue
            if audit and 'duration_seconds' in audit:
                old=report['best_prediction']
                if old is None or abs(audit['duration_seconds']-settings['target_seconds'])<abs(old['duration_seconds']-settings['target_seconds']):report['best_prediction']=audit
            metadata_physical=_trial_identity(plan,trial_rows,rate) if plan and plan.get('sections') else None
            duplicate=metadata_physical is not None and metadata_physical in refused_metadata
            if metadata_physical:refused_metadata.add(metadata_physical)
            chapter_order=list(plan['order']) if plan else list(failed_order or ())
            bad=[k for k,t in zip(chapter_order,(audit or {}).get('chapters_seconds') or ())
                 if not 119.95<=t<=300.05]
            if not duplicate:
                for k in bad:pacing_history[k]=pacing_history.get(k,0)+1
            note(stage='metadata_refusal',attempt=attempt,reason=str(error),proposal=proposal.reason,
                 ids=list(proposal.ids),order=chapter_order,physical=metadata_physical,outside_limits=bad,
                 audit=audit,pair=pair,failed_sources=list(sources),planning_seconds=time.perf_counter()-begin)
            if audit and plan:check_capacity(plan)
            # On resume the old refusal is durable but the in-memory queue
            # is gone. Restore options once, without retrying its audio.
            if duplicate and metadata_physical in expanded_metadata:continue
            if metadata_physical:expanded_metadata.add(metadata_physical)
            # Several missing ordinary chapters can require more replacements
            # than the currently analyzed reserve pool. Admit the next small
            # reserve batch now before enumerating many equivalent poor routes.
            if audit and plan and not report['audio_attempts']:
                deficit=audit.get('minimum_normal_count',0)-audit.get('normal_count',0)
                available=len(set(by_id)-set(proposal.ids)-unsupported)
                if deficit>0 and deficit>=available:admit_reserves()
            options=next_options(proposal,plan,trial_rows,pair=pair,owner=owner,audit=audit,failed_order=failed_order)
            # Lower viable counts must get a real chance before the existing
            # queue of many single substitutions at the same failing count.
            shorter=[option for option in options if len(option.ids)<len(proposal.ids) and option.chapter_target is not None]
            focused=[item for item in options if item.reason.startswith('quota-preserving')]
            enqueue([*focused,*shorter],front=True)
            enqueue(option for option in options if len(option.ids)>=len(proposal.ids) or option.chapter_target is None)
            continue
        except Exception as error:
            report['status']='service_failure';note(stage='service_failure',attempt=attempt,error_type=type(error).__name__,reason=str(error),info=getattr(error,'info',None));raise
        physical=_trial_identity(plan,trial_rows,rate)
        blocking_pairs=[pair for pair in zip(plan['order'],plan['order'][1:]) if _trial_identity(plan,trial_rows,rate,pair) in refused_contexts]
        blocked=bool(blocking_pairs)
        if physical in seen_physical or physical in refused_programmes or blocked:
            note(stage='identical_physical_proposal_skipped',attempt=attempt,physical=physical,known_refused_local_context=blocked)
            if physical not in seen_physical:
                enqueue(next_options(proposal,plan,trial_rows,pair=blocking_pairs[0] if blocked else None,audit=pacing))
            continue
        seen_physical.add(physical);report['best_prediction']=pacing
        write_json(attempt_work/'plan.json',plan);write_json(attempt_work/'selected_records.json',trial_rows)
        note(stage='candidate_ready',attempt=attempt,proposal=proposal.reason,physical=physical,order=plan['order'],
             predicted=pacing,planning_seconds=time.perf_counter()-begin)
        try:
            missing=[r for r in trial_rows if r['id'] not in prepared]
            if missing:prepared.update(prepare(missing))
            report['audio_attempts']+=1
            manifest=renderer(trial,trial_rows,plan,prepared_data={r['id']:deepcopy(prepared[r['id']]) for r in trial_rows})
        except TransitionFailure as error:
            pair=(error.outgoing,error.incoming);journal_path=attempt_work/'render/window_recovery.json'
            journal=read_json(journal_path) if journal_path.is_file() else {}
            full,full_rows,anchor,anchor_rows=_recovery_states(plan,trial_rows,journal,pair)
            full=getattr(error,'failed_candidate_plan',full);full_rows=getattr(error,'failed_candidate_records',full_rows)
            if pair[0] in full['order'] and pair[1] in full['order']:
                refused_contexts.add(_trial_identity(full,full_rows,rate,pair))
                if (_exhausted_opening(plan, journal, pair)
                        or _exhausted_local_pair(plan, journal, pair)):
                    refused_contexts.add(_trial_identity(plan,trial_rows,rate,pair))
            refused_programmes.add(physical)
            owner = error.evidence.get('failed_track')
            if owner in pair and owner in by_id:
                refusal_counts[owner] = refusal_counts.get(owner, 0) + 1
            note(stage='finite_musical_refusal',attempt=attempt,pair=list(pair),owner=owner,
                 reason=str(error),physical=physical,journal=str(journal_path) if journal else None)
            enqueue(next_options(proposal,anchor,anchor_rows,pair=pair,owner=error.evidence.get('failed_track')),front=True)
            continue
        except RenderSearchBudgetExceeded as error:
            info=error.info;kind=info.get('kind')
            if kind!='local':
                report['status']='budget_failure';note(stage='programme_budget_failure',attempt=attempt,info=info,reason=str(error));raise
            # A local quota is a service/debt constraint on this context,
            # NOT proof of a faulty source or bad audio. Change incident
            # context without adding a musical refusal to the durable ledger.
            ids=tuple(x for x in info.get('source_ids',()) if x in plan['order']);pair=None
            incident=set(zip(plan['order'],plan['order'][1:]))
            if len(ids)==2 and ids in incident:pair=ids
            elif len(ids)==1:
                i=plan['order'].index(ids[0]);pair=(plan['order'][i-1],ids[0]) if i else (ids[0],plan['order'][i+1])
            note(stage='local_budget_context_exhausted',attempt=attempt,info=info,physical=physical,reason=str(error),musical_refusal=False)
            if pair:enqueue(next_options(proposal,plan,trial_rows,pair=pair),front=True)
            else:raise
            continue
        except (ProgrammePacingError,PlaytimeRefusal) as error:
            refused_programmes.add(physical);note(stage='actual_pacing_refusal',attempt=attempt,reason=str(error),audit=error.audit,physical=physical)
            effective_path=attempt_work/'effective_plan.json';effective_rows=attempt_work/'effective_records.json'
            completed=attempt_work/'render.json'
            if completed.is_file() and effective_path.is_file() and effective_rows.is_file():
                plan=read_json(effective_path);trial_rows=read_json(effective_rows)
            enqueue(next_options(proposal,plan,trial_rows,audit=error.audit));continue
        except RenderError as error:
            # The stock renderer wraps its typed chapter failure in RenderError.
            # A bare RenderError may instead be an invariant/service problem.
            if not isinstance(error.__cause__,PlaytimeRefusal):
                note(stage='unclassified_render_failure',attempt=attempt,reason=str(error));raise
            refused_programmes.add(physical);audit=error.__cause__.audit
            note(stage='actual_pacing_refusal',attempt=attempt,reason=str(error),audit=audit,physical=physical)
            anchor=getattr(error,'failed_candidate_plan',plan);anchor_rows=getattr(error,'failed_candidate_records',trial_rows)
            enqueue(next_options(proposal,anchor,anchor_rows,audit=audit));continue
        except Exception as error:
            # No source mutation for storage/model/index/worker/service errors.
            report['status']='service_failure';note(stage='service_failure',attempt=attempt,error_type=type(error).__name__,reason=str(error),info=getattr(error,'info',None));raise
        if not isinstance(manifest,dict) or not manifest.get('render') or not manifest.get('exports',{}).get('flac',{}).get('full_decode_ok'):
            raise RuntimeError('Programme renderer returned no completely verified FLAC manifest')
        actual_plan=manifest.get('plan',plan);actual_records=manifest.get('selection_and_analysis',trial_rows)
        actual=require_actual(actual_plan,actual_records,manifest['render'])
        report['status']='verified';report['actual']=actual;note(stage='verified',attempt=attempt,physical=physical,actual=actual)
        return manifest
    report['status']='exhausted';note(stage='exhausted',unique_requests=len(seen_requests),unique_physical=len(seen_physical),remaining_proposals=len(queue))
    raise ProgrammeExhausted(report)


def run(args,playlist,request,session):
    """Production entry: one session/index, one pool analysis, lazy preparation."""
    from .cli import analyze,plan,render
    from .adapters import prepare_tracks
    from .render_index import enable
    from .storage import read_json,write_json
    from .storage_budget import validate_storage_path
    output=Path(args.output);name=args.name
    if Path(name).name!=name or any(c in name for c in '/\\:'):raise ValueError('Use a simple output filename stem')
    automatic=bool((playlist.get('programme') or {}).get('automatic_selection'))
    index=enable(session,str(output/name),track_count=request.target_count,programme_limit_enabled=not automatic)
    work=Path(args.work).resolve();validate_storage_path(work)
    session.watch_work(work)
    index.retained_artifact_roots=tuple(dict.fromkeys((*index.retained_artifact_roots,work)))
    # This is owned by this programme, not by the optional user-wide cache.
    # A retained work directory can resume verified analysis JSON + stem files;
    # ordinary make still removes its complete temporary working directory.
    checkpoint=work/'analysis-checkpoint';validate_storage_path(checkpoint)
    args._analysis_checkpoint=str(checkpoint)
    progress_path=work/'analysis_progress.json'
    from .reporting import archive_existing_report
    archive_existing_report(progress_path)
    progress={'schema_version':1,'status':'analyzing','completed':{},'failed':None}
    import threading
    progress_lock=threading.Lock()
    def save_progress(status=None,error=None):
        with progress_lock:
            if status:progress['status']=status
            if error:progress['failed']={'type':type(error).__name__,'reason':str(error)}
            write_json(progress_path,progress)
    def analyzed(record):
        with progress_lock:
            progress['completed'][record['id']]={'path':record['path'],'source_identity':_source_identity(record)}
            write_json(progress_path,progress)
    def analyze_batch(trial,phase):
        save_progress('analyzing')
        try:
            with session.phase(phase):rows=analyze(trial,on_analyzed=analyzed)
        except BaseException as error:
            try:save_progress('analysis_failed',error)
            except OSError:pass # Preserve the original storage/service error.
            raise
        save_progress('analysis_complete')
        return rows
    records=analyze_batch(args,'analysis_wall')
    index.source_identities.update({r['id']:_source_identity(r) for r in records})
    args._programme_work_root=_work_root(work)
    preparation=args._programme_work_root/'prepared';validate_storage_path(preparation)
    noise=read_json(args.noise_profiles) if args.noise_profiles else None
    provided=read_json(args.prepared) if args.prepared else {}
    def prepare(rows):
        if getattr(args, 'rolling_storage', False):
            return {r['id']: provided.get(r['id']) for r in rows}
        with session.phase('programme_preparation_wall'):
            known={r['id']:provided[r['id']] for r in rows if r['id'] in provided}
            missing=[r for r in rows if r['id'] not in known]
            if missing:known.update(prepare_tracks(missing,preparation,audamcp=args.audamcp,ffmpeg=args.ffmpeg,git=args.git,
                noise_profiles=noise,sample_rate=args.sample_rate,progress=lambda text:print(text,flush=True)))
            return known
    def planner(trial,rows,**controls):
        with session.phase('planning_wall'):return plan(trial,rows,**controls)
    def grow(existing):
        with session.phase('reserve_selection_wall'):
            tracks=expand_reserve_batch(playlist,existing,request,ffprobe=args.ffprobe,
                                        **rolling_pool_options(args))
        if not tracks:return []
        # Commit identities before potentially interrupted model work so a
        # restart revisits the same reserves and their verified cache entries.
        write_json(Path(args.work)/'programme_playlist.json',playlist)
        work=args._programme_work_root/f'analysis-reserve-{len(existing):03}';validate_storage_path(work);work.mkdir(exist_ok=False)
        trial=copy(args);trial.work=str(work);trial._programme_playlist={'tracks':tracks}
        new=analyze_batch(trial,'reserve_analysis_wall')
        index.source_identities.update({r['id']:_source_identity(r) for r in new})
        return new
    from .rolling_prefix import local_retries
    with local_retries(getattr(args, 'rolling_storage', False), shared_root=args._programme_work_root):
        return recover_programme(args,records,playlist,request,planner=planner,renderer=render,prepare=prepare,grow=grow if automatic else None,
                                report_path=output/f'{name}_programme_recovery.json')
