"""Opt-in extension for the stopped finite one-slot dispatcher.

Old variants, accepted recipe identities and native/overlap receipts are not
modified. Four new variants are inserted immediately before the old terminal
switch. New varispeed has a different source record/key and is explicit; no
ordinary pitch-preserving producer or previously accepted deck changes.
"""
from __future__ import annotations
import ast,copy,hashlib,json,math,time
from pathlib import Path

try:
    from . import qualified_echo_ladder as echo, qualified_echo_recipes as recipe
    from .phrase_bass_swap import pcm_sha256,warp_evidence_sha256
    from .strict_ladder import digest as catalogue_digest
except ImportError:
    import qualified_echo_ladder as echo
    import qualified_echo_recipes as recipe
    from phrase_bass_swap import pcm_sha256,warp_evidence_sha256
    from strict_ladder import digest as catalogue_digest

VARI='exact_varispeed_legacy'
METHODS=(*recipe.METHODS,VARI)
MAX_PITCH_CENTS=50
RATE_BOUNDS=(2**(-MAX_PITCH_CENTS/1200),2**(MAX_PITCH_CENTS/1200))


def extended(old):
    """Keep all 241 consumed-capable ordinary ranks byte-identical."""
    digest=catalogue_digest
    if not old or old[-1]['method']!='native_switch' or any(n['method'] in METHODS for n in old):raise ValueError('Original finite catalogue required')
    initial=copy.deepcopy(old[:-1]);seed={'id':'M_EXACT_VARISPEED_LEGACY','method':VARI,'bars':8,'recipe_version':1,'maximum_attempts':1,
        'automatic_allowed':True,'runtime_binding_qualified':True,'name':'Explicit small-pitch-change exact sample transport plus Zhilin handoff','preflight_checks':['native_CUE_meter','window_capacity','protected_material','playback_budget','musical_tempo_limits','actual_rate_safety','actual_final_deck_and_combined_acoustic_checks'],
        'attempts':[{'slot':1,'cue_preference':'best_from_saved_cues','state':'one_preflight_required'}]}
    seed['variant_id']=digest({'method':VARI,'bars':8,'recipe_version':1,'maximum_pitch_cents':MAX_PITCH_CENTS})
    nodes=[seed]
    for method in recipe.METHODS:
        n=echo._variant(method);n['automatic_allowed']=True;n['runtime_binding_qualified']=True;nodes.append(n)
    for n in nodes:n['rank']=len(initial)+1;initial.append(n)
    terminal=copy.deepcopy(old[-1]);terminal['rank']=len(initial)+1;initial.append(terminal)
    assert initial[:len(old)-1]==old[:-1]
    return initial


def install_catalogue(base,descriptor):
    digest=catalogue_digest
    original=base.compile_tree
    def compile_extended(families):
        all_nodes=original(families);old=[dict(n,rank=i+1)for i,n in enumerate(n for n in all_nodes if n['automatic_allowed'])]
        new=extended(old)
        if digest(old)!=descriptor['old_catalogue_sha256']or digest(new)!=descriptor['new_catalogue_sha256']:raise RuntimeError('Exact continuation catalogue changed')
        # Existing unavailable proposals remain unavailable, after the active
        # list (FiniteSearch filters/re-ranks them before executing).
        return new+[n for n in all_nodes if not n['automatic_allowed']]
    base.compile_tree=compile_extended


def _source_contract():
    folder=Path(__file__).resolve().parent
    values={name:hashlib.sha256((folder/name).read_bytes()).hexdigest()for name in ('attack_anchor_varispeed.py','attack_timing_exact.py','continuation_effects.py')}
    return {'algorithm':'explicit_sample_varispeed_v1','pitch_preserved':False,'maximum_pitch_cents':MAX_PITCH_CENTS,'files':values}


def _pitch_eligible(plan,records,source):
    # Native pitch may vary only inside a small explicit bound. Final exact
    # slope and acoustic tests still run. No change to harmonic ordering.
    return any(r['id']==source for r in records)


def _choose_source(search,pair):
    order=search.current_plan['order'] if search.current_plan is not None else None
    if order is None:
        # The order is locked and recorded before any selection on resume.
        order=json.loads((search.root/'BUILD_REQUEST.json').read_text('utf8'))['source_order']
    for identity in (pair[1],pair[0]):
        i=order.index(identity);incident=[tuple(order[j:j+2])for j in (i-1,i)if 0<=j<len(order)-1]
        if all(p==pair or search._book(p).state['accepted'] is None for p in incident):return identity
    raise ValueError('Explicit varispeed cannot change either deck without disturbing an already accepted adjacent overlap')


def install_mixer(search,adapters,single_mix,wave):
    from superdj_rebuild.errors import ServiceBlocked
    from superdj.transition_quality import TransitionFailure
    original_controls=adapters.controls;original_mix=single_mix.mix_candidate
    def controls(candidate):
        method=candidate.get('method')
        if method not in METHODS:return original_controls(candidate)
        if method==VARI and not candidate.get('varispeed_track_id'):
            candidate['varispeed_track_id']=_choose_source(search,tuple(candidate['pair']))
            candidate['source_transport_contract']=_source_contract()
        return original_controls({**candidate,'method':'zhilin_legacy'})
    adapters.controls=controls

    def mark_wave():
        target=wave.get()
        if target is not None:target['produced']=True

    def mix(reader,clips,t,c,rate,phase):
        method=c['method']
        if method not in METHODS:return original_mix(reader,clips,t,c,rate,phase)
        if method==VARI:
            selected=c.get('varispeed_track_id');clip=next((x for x in clips if x['id']==selected),None)
            if not clip or not (clip.get('warp')or{}).get('explicit_pitch_changing_varispeed'):raise ServiceBlocked('Explicit transport evidence absent; no ordinary backend substitution',producer_started=False)
            mixed,proof=original_mix(reader,clips,t,{**c,'method':'zhilin_legacy'},rate,phase)
            proof['explicit_pitch_changing_transport']={'source':selected,'receipt':clip['warp']['explicit_pitch_changing_varispeed']}
            return mixed,proof
        from superdj import mixing
        n=t['overlap_frames'];A=reader.read_region(clips[0],n,tail=True);B=reader.read_region(clips[1],n,tail=False)
        va=reader.read_region(clips[0],n,tail=True,voice=True);vb=reader.read_region(clips[1],n,tail=False,voice=True)
        provenance={}
        if va is None:va,provenance['tail']=_voice(A,rate,reader.folder,'out',reader.ffmpeg)
        if vb is None:vb,provenance['head']=_voice(B,rate,reader.folder,'in',reader.ffmpeg)
        t=copy.deepcopy(t);t.update(frequency_processing={'bass_hz':180.,'high_hz':3500.,'tonal_conflict_risk':False},finite_recipe_actual_mid_mode='legacy',vocal_processing={'executed':False},percussion_estimates=None)
        gains,curves=mixing.recorded_envelopes(n,t['beats'],t,style='zhilin',beat_phase=phase)
        binding={role:{'id':clip['id'],'final_overlap_pcm_sha256':pcm_sha256(x,rate),'warp_evidence_sha256':warp_evidence_sha256(clip['warp'],role),'voice_pcm_sha256':pcm_sha256(v,rate),'voice_provenance':provenance.get(role)or'actual aligned clip vocal stream'}for role,clip,x,v in (('tail',clips[0],A,va),('head',clips[1],B,vb))}
        packet=None
        try:
            if method==recipe.LOOP:
                packet=_loop_packet(search,clips[0],rate);binding['tail']['prepared_drum_sha256']=packet['prepared_drum_sha256']
            mixed,proof=echo.dispatch_candidate(echo._variant(method),A,B,rate,phase=phase,gains=gains,clips=clips,transition=t,binding=binding,vocal_out=va,vocal_in=vb,loop_packet=packet,directory=reader.folder/'reviewed-echo',ffmpeg=reader.ffmpeg,on_waveform=mark_wave)
        except echo.EchoRefused as exc:
            raise TransitionFailure(t['from'],t['to'],str(exc),evidence={'stage':'actual reviewed echo','effect':method,'original_evidence':getattr(exc,'evidence',None)})from exc
        except echo.UnqualifiedEcho as exc:
            if str(exc).startswith(('Combined percussion fronts remain unverified','Known native initial fronts remain unverified','Recovered bass attacks remain unverified')):
                raise TransitionFailure(t['from'],t['to'],str(exc),evidence={'stage':'actual reviewed echo acoustic recognition','effect':method,'original_evidence':getattr(exc,'evidence',None)})from exc
            raise ServiceBlocked('Reviewed echo input contract could not execute: '+str(exc),producer_started=False)from exc
        except ValueError as exc:
            if str(exc).startswith(('Original native loop seam refused','Native percussion repeat would require','Wet loop source has fewer','Actual repeated wet percussion fails')):
                raise TransitionFailure(t['from'],t['to'],str(exc),evidence={'stage':'reviewed native percussion loop gate','effect':method})from exc
            raise
        t['frequency_processing']={**t['frequency_processing'],**curves,'musical_handoff_continuity':proof['continuity'],'adaptive_mid_energy':{'mode':'legacy','applied':False}}
        t['vocal_processing']={'executed':method==recipe.VOCAL,'method':'explicit reviewed foreground echo' if method==recipe.VOCAL else 'none'}
        t['blended_front_audit']=proof['combined_front']['result'];t['quality_gate']={'passed':True,'energy':proof['energy'],'vocals':proof['voice'],'reliability':proof['coverage'],'local_rhythm_coverage':proof['local'],'impulse':proof['impulse']}
        t['reviewed_effect_audit']=proof
        return mixed,t
    single_mix.mix_candidate=mix


def _voice(x,rate,folder,side,ffmpeg):
    import numpy as np,soundfile as sf
    from scipy.signal import resample_poly
    from superdj.execution import current
    from superdj.stems import configuration,separate
    session=current();cfg=configuration()
    if session is None or cfg is None:raise RuntimeError('Need admitted exact final voice estimator')
    folder=Path(folder);path=folder/('reviewed-echo-voice-'+side+'.wav');key=pcm_sha256(x,rate)
    if path.exists():raise RuntimeError('Unexpected prior echo voice input')
    session.check_storage();sf.write(path,x,rate,subtype='FLOAT');session.check_storage()
    try:
        est=separate(path,key,session.root/'final-percussion',cfg,ffmpeg);v,sr=sf.read(est['path'],dtype='float32',always_2d=True)
        if sr!=rate:
            d=math.gcd(sr,rate);v=resample_poly(v,rate//d,sr//d,axis=0)
        if len(v)<len(x)or len(v)-len(x)>2 or v.shape[1]!=2 or not np.isfinite(v).all():raise RuntimeError('Actual final voice estimate geometry differs')
        return v[:len(x)].copy(),est['provenance']
    finally:path.unlink(missing_ok=True)


def _loop_packet(search,clip,rate):
    import soundfile as sf
    from superdj.execution import current
    import result_archive
    warp=clip['warp'];mapping=warp['input_output_beat_mapping']['tail'];events={int(e['beat']):e for e in warp['source_kick_alignment']['tail']['events']};sx=[round(p['source_seconds']*rate)for p in mapping[:17]]
    for j in range(1,16):
        if j in events:sx[j]=round(events[j]['source_seconds']*rate)
    origin=sx[0]-round(1.25*rate);end=sx[-1]+round(rate/12);p=search.current_files[clip['id']]['drum_path'];session=current()
    if origin<0:raise ValueError('Original native loop seam refused: unavailable native preroll')
    h=session.digest(p);actual=result_archive.ensure(p,session)
    with sf.SoundFile(actual)as f:
        if f.samplerate!=rate or f.channels!=2 or f.frames<end:raise ValueError('Original native loop seam refused: inadequate source context')
        f.seek(origin);native=f.read(end-origin,dtype='float32',always_2d=True)
    return {'source':native,'source_origin_frame':origin,'source_frames':sx,'known_beats':set(events),'source_pcm_sha256':pcm_sha256(native,rate),'prepared_drum_sha256':h,'source_track_id':clip['id'],'sample_rate':rate}


def decorate_records(rows,methods):
    by={}
    for method in methods.values():
        if method['method']==VARI:
            identity=method['varispeed_track_id'];contract=method['source_transport_contract']
            if identity in by and by[identity]!=contract:raise RuntimeError('Conflicting explicit transports')
            by[identity]=contract
    return [{**r,'explicit_varispeed_contract':by[r['id']]}if r['id']in by else r for r in rows]


def exact_stretch(source,target,warp,sample_rate,contract):
    import soundfile as sf
    from superdj.render import SourceWindowError
    from attack_anchor_varispeed import varispeed_from_warp
    x,sr=sf.read(source,dtype='float32',always_2d=True)
    if sr!=sample_rate:raise RuntimeError('Explicit varispeed sample rate mismatch')
    begun=time.monotonic()
    cents=int(contract.get('maximum_pitch_cents',MAX_PITCH_CENTS));bounds=(2**(-cents/1200),2**(cents/1200))
    y,evidence=varispeed_from_warp(x,warp,sample_rate,explicit_pitch_change=True,approved_rate_bounds=bounds);del x
    sf.write(target,y,sample_rate,subtype='FLOAT');del y
    warp['explicit_pitch_changing_varispeed']={**evidence,'contract':contract,'elapsed_seconds':time.monotonic()-begun}


def exact_deck_stretch(source,target,warp,sample_rate,record):
    from superdj.render import SourceWindowError
    contract=record['explicit_varispeed_contract']
    if warp.get('adaptive_varispeed_declined'):return False
    try:exact_stretch(source,target,warp,sample_rate,contract);return True
    except ValueError as e:
        if 'exceeds approved playback-rate band' in str(e):
            if contract.get('adaptive_before_first_stretch'):
                # This is an exact pre-DSP route selection: no physical
                # varispeed has occurred, so use the original transport once.
                warp['adaptive_varispeed_declined']={'reason':str(e),'ordinary_fallback_before_new_DSP':True};return False
            raise SourceWindowError(record['id'],list(warp.get('source_kick_alignment',{})),str(e),{'stage':'explicit varispeed pitch bound','warp':warp})from e
        raise


def install_render(factory):
    """Opt-in AST adapter; preserve the stock path for every old route."""
    fn=copy.deepcopy(factory.FN)
    class Inject(ast.NodeTransformer):
        stretches=0;loops=0;breaks=0
        def visit_Expr(self,node):
            text=ast.unparse(node)
            if text.startswith('_run([rubberband,') and 'clip_input.name' in text and 'clip_output.name' in text:
                self.stretches+=1
                code="if not (record.get('explicit_varispeed_contract') and __import__('continuation_effects').exact_deck_stretch(clip_input,clip_output,warp,sample_rate,record)):\n "+text
                return ast.copy_location(ast.parse(code).body[0],node)
            return self.generic_visit(node)
        def visit_For(self,node):
            if ast.unparse(node.target)=='attempt' and ast.unparse(node.iter)=='range(10)':
                self.loops+=1;node.iter=ast.parse("range(1 if warp.get('explicit_pitch_changing_varispeed') else 10)",mode='eval').body
            return self.generic_visit(node)
        def visit_If(self,node):
            if ast.unparse(node.test)=='maximum is None or maximum <= 0.003 or attempt == 9':
                self.breaks+=1;node.test=ast.parse("warp.get('explicit_pitch_changing_varispeed') or maximum is None or maximum <= 0.003 or attempt == 9",mode='eval').body
            return self.generic_visit(node)
    injector=Inject();fn=injector.visit(fn)
    if (injector.stretches,injector.loops,injector.breaks)!=(2,1,1):raise RuntimeError('Frozen explicit-stretch boundary changed')
    factory.FN=ast.fix_missing_locations(fn)
    original_load=factory.load
    def load(plan,mix):
        f=original_load(plan,mix);original_voice=f.__globals__['_aligned_vocals']
        def voice(stem,directory,position,**kw):
            warp=kw.get('warp')or{}
            if not warp.get('explicit_pitch_changing_varispeed'):return original_voice(stem,directory,position,**kw)
            return _varispeed_voice(stem,directory,position,**kw)
        f.__globals__['_aligned_vocals']=voice
        return f
    factory.load=load


def _varispeed_voice(stem,directory,position,*,ffmpeg,rubberband,engine,sample_rate,first_frame,source_frames,output_frames,gain,warp,backend_options=None):
    """Exact same source trim, gain, map, output count as the stereo deck."""
    import soundfile as sf
    from superdj.render import _run,_copy_region
    directory=Path(directory);decoded=directory/f'voice-{position+1:02d}-decoded.wav';cut=directory/f'voice-{position+1:02d}-input.wav';out=directory/f'voice-{position+1:02d}.wav'
    _run([ffmpeg,'-nostdin','-v','error','-y','-i',str(stem['path']),'-ac','2','-ar',str(sample_rate),'-c:a','pcm_f32le',str(decoded)])
    with sf.SoundFile(decoded)as src,sf.SoundFile(cut,'w',samplerate=sample_rate,channels=2,subtype='FLOAT')as dest:
        if src.frames<first_frame+source_frames:raise RuntimeError('Aligned voice shorter than selected deck')
        src.seek(first_frame);_copy_region(src,dest,source_frames,gain)
    decoded.unlink();exact_stretch(cut,out,copy.deepcopy(warp),sample_rate,warp['explicit_pitch_changing_varispeed']['contract']);cut.unlink()
    if sf.info(out).frames!=output_frames:raise RuntimeError('Exact aligned voice frame count differs')
    return str(out)
