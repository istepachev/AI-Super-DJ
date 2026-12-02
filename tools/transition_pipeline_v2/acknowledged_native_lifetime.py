AUTHORIZED_SWITCHES={}
"""Caller-only disposable-decoder lifetime at acknowledged native boundaries."""
from contextlib import closing,contextmanager
from pathlib import Path
import hashlib,inspect,types,json

def code_digest(code):
    def value(v):
        if isinstance(v,types.CodeType):return payload(v)
        if isinstance(v,bytes):return {'bytes':v.hex()}
        if isinstance(v,tuple):return {'tuple':[value(x)for x in v]}
        if isinstance(v,frozenset):return {'frozenset':sorted((value(x)for x in v),key=lambda x:json.dumps(x,sort_keys=True))}
        if v is None or isinstance(v,(str,int,float,bool)):return v
        raise TypeError('Unexpected frozen code constant')
    def payload(c):
        names=('co_argcount','co_posonlyargcount','co_kwonlyargcount','co_nlocals','co_stacksize','co_flags',
            'co_code','co_consts','co_names','co_varnames','co_freevars','co_cellvars','co_filename',
            'co_name','co_qualname','co_firstlineno','co_linetable','co_exceptiontable')
        return {name:value(getattr(c,name))for name in names}
    return hashlib.sha256(json.dumps(payload(code),sort_keys=True,allow_nan=False).encode()).hexdigest()

def frozen_render_one_contract(render_plan):
    outer=inspect.unwrap(render_plan).__code__
    codes=[c for c in outer.co_consts if isinstance(c,types.CodeType) and c.co_name=='render_one']
    if len(codes)!=1:raise RuntimeError('Frozen native iterator callable is ambiguous')
    code=codes[0];source=Path(outer.co_filename).resolve()
    with source.open('rb')as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
    return code,source,digest,code_digest(code)

@contextmanager
def acknowledged_native_boundaries(session, *, renderer, order, render_source_sha256,
        render_one_code_sha256, after_acknowledged, after_complete, after_native_result=None):
    target,source,source_sha,code_sha=frozen_render_one_contract(renderer)
    if source_sha!=render_source_sha256 or code_sha!=render_one_code_sha256:
        raise RuntimeError('Frozen rendering implementation changed')
    if session.cpu_jobs!=1:raise RuntimeError('Acknowledged boundaries require the existing serial CPU policy')
    original=session.cpu_imap;expected=tuple(order)
    def managed(function,values):
        recognized=(getattr(function,'__code__',None)is target
            and getattr(function,'__module__',None)=='superdj.render'
            and getattr(function,'__qualname__',None)=='render_plan.<locals>.render_one')
        upstream=original(function,values)
        if not recognized:return upstream
        closure=dict(zip(function.__code__.co_freevars,function.__closure__ or ()))
        if 'transitions'not in closure:raise RuntimeError('Frozen transition metadata unavailable')
        transitions=closure['transitions'].cell_contents
        if not isinstance(transitions,list)or len(transitions)!=max(0,len(expected)-1):raise RuntimeError('Unexpected transition count')
        def iterate():
            acknowledged=[];clips=[]
            with closing(upstream):
                for value in upstream:
                    position,identity,result=value
                    if position!=len(acknowledged) or position>=len(expected) or identity!=expected[position]:
                        raise RuntimeError('Native result order differs from the admitted programme')
                    yield value
                    # This code is reached only when the consumer requests next().
                    # GeneratorExit/consumer failure on this item skips this acknowledgement.
                    clip=result['clip'];acknowledged.append(identity)
                    clips.append(dict(id=identity,output_frames=clip['output_frames'],audio_path=clip['audio_path']))
                    after_acknowledged(session,dict(acknowledged_id=identity,acknowledged_ids=tuple(acknowledged),
                        global_set_check_complete=False,full_render_complete=False,ready=False))
                    if after_native_result is not None:after_native_result(session,identity,result)
            if tuple(acknowledged)!=expected:raise RuntimeError('Native iterator ended prematurely')
            frames=[]
            for position,transition in enumerate(transitions):
                n=transition['overlap_frames']
                if transition['from']!=expected[position]or transition['to']!=expected[position+1]or not isinstance(n,int)or isinstance(n,bool)or not 0<=n<min(clips[position]['output_frames'],clips[position+1]['output_frames']):raise RuntimeError('Invalid actual transition geometry')
                if n==0 and (transition.get('mode')!='bar_tempo_reset'or transition.get('native_switch_authority_sha256')!=AUTHORIZED_SWITCHES.get((transition['from'],transition['to']))):raise RuntimeError('Unreviewed zero-overlap boundary')
                frames.append(n)
            for position,clip in enumerate(clips):
                incoming=frames[position-1]if position else 0
                outgoing=frames[position]if position<len(frames)else 0
                if incoming+outgoing>=clip['output_frames']:raise RuntimeError('Insufficient actual clip body')
            predicted_frames=sum(c['output_frames']for c in clips)-sum(frames)
            if predicted_frames<=0:raise RuntimeError('Invalid actual premix geometry')
            after_complete(session,dict(native_iteration_naturally_completed=True,
                actual_native_frames=sum(c['output_frames']for c in clips),actual_overlap_frames=tuple(frames),
                actual_predicted_premix_frames=predicted_frames,resource_formula='stock render.py predicted_frames; no audio or QA changes',
                global_set_check_complete=False,full_render_complete=False,ready=False,clips=clips,
                premix_upper_bound_bytes=predicted_frames*8+1048576))
        return iterate()
    session.cpu_imap=managed
    try:yield
    finally:session.cpu_imap=original
