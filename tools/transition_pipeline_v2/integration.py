"""Guarded opt-in transforms for the next isolated engine, never old outputs.

Pure source transformations, no file writes or imports of renderer_factory.
The driver must install in its new isolated directory before starting.
"""
from pathlib import Path
import hashlib


def one(src, old, new):
    if src.count(old)!=1:raise ValueError('Integration boundary changed: '+old[:100])
    return src.replace(old,new)


def effect_source(src):
    old="""            for field in('path','vocal_path','drum_path'):
                ensure_exact_baseline(newfiles[identity][field],search.index.session)
            p,alignment=align(newfiles[identity],identity,getattr(search,'alignment_root',search.root),admission,search.lease)
            loop_fields=('first_seconds','last_seconds','copies','bars','added_seconds','phase_origin_seconds','join_context_seconds','source_sha256')
            params=node.get('semitones')if use_pitch else {k:view['edit'][k]for k in loop_fields}
            input_hashes={k:sha(p[k])for k in('path','vocal_path','drum_path')}"""
    new="""            from work_reuse import Effects, persist_tool
            if not hasattr(search,'indexed_effects'):search.indexed_effects=Effects()
            loop_fields=('first_seconds','last_seconds','copies','bars','added_seconds','phase_origin_seconds','join_context_seconds','source_sha256')
            params=node.get('semitones')if use_pitch else {k:view['edit'][k]for k in loop_fields}
            p,alignment,input_hashes=search.indexed_effects.inputs(search,newfiles[identity],identity,'pitch'if use_pitch else'loop',params,align,admission,ensure_exact_baseline,sha)"""
    src=one(src,old,new)
    src=one(src,"            saved_tool.parent.mkdir(exist_ok=True)\n            saved_tool.write_text(json.dumps([r,p,proof],ensure_ascii=False,indent=2),encoding='utf8')","            persist_tool(saved_tool,r,p,proof)")
    compile(src,'isolated-source-effects.py','exec');return src


def ladder_sources(sources):
    """Every active original reader is explicitly converted; stale raw reads
    are rejected by the installer. Historical manual repair scripts are not
    automatically enabled for a new build.
    """
    s=dict(sources)
    s['finite_search.py']=one(s['finite_search.py'],'from strict_ladder import OrderedLadder,digest,LadderProtocolError',
        'from strict_ladder import OrderedLadder,digest,LadderProtocolError\nfrom journal import ladder_adapter\nOrderedLadder=ladder_adapter(OrderedLadder)')
    s['run_rebuild.py']=one(s['run_rebuild.py'],"rd(V/'ladders'/('_'.join(pending['pair'])+'.json'))", "__import__('journal').read_state(V/'ladders'/('_'.join(pending['pair'])+'.json'))")
    s['run_rebuild.py']=one(s['run_rebuild.py'],'from finite_search import FiniteSearch,DEPS,AcceptedDependencyChanged',
        'import finite_search as _indexed_finite, source_invariant_retention as _indexed_invariant\nfrom activate_pipeline import activate_planner\nPIPELINE_INDICES=activate_planner(_indexed_finite,_indexed_invariant)\nfrom finite_search import FiniteSearch,DEPS,AcceptedDependencyChanged')
    s['run_rebuild.py']=one(s['run_rebuild.py'],'   from early_overlap import install as install_early_overlap',
        '   from early_routes import install as install_earlier_routes\n   install_earlier_routes(adapters_fixed)\n   from early_overlap import install as install_early_overlap')
    a=s['wavpack_archives.py']
    a=one(a,"json.loads((V/'ladders'/('_'.join(pair)+'.json')).read_text('utf8'))","__import__('journal').read_fields(V/'ladders'/('_'.join(pair)+'.json'),'binding')")
    a=one(a,"book=json.loads(book_path.read_text('utf8'))","book=__import__('journal').read_fields(book_path,'active','steps')")
    s['wavpack_archives.py']=a
    s['sealed_input_archives.py']=one(s['sealed_input_archives.py'],"  with(V/'ladders'/name).open('rb')as f:\n   if hashlib.file_digest(f,'sha256').hexdigest()!=h:return{}", "  if hashlib.sha256(__import__('journal').snapshot_bytes(V/'ladders'/name)).hexdigest()!=h:return{}")
    old="book=json.loads(book_path.read_text('utf8'))"
    if s['complete_partial_pitch.py'].count(old)!=2:raise ValueError('Partial pitch recovery readers changed')
    s['complete_partial_pitch.py']=s['complete_partial_pitch.py'].replace(old,"book=__import__('journal').read_state(book_path)")
    recovery=s['recover_lost_completed_effect.py']
    recovery=one(recovery,"json.loads(old_book.read_text('utf8'))", "__import__('journal').read_state(old_book)")
    recovery=one(recovery,"book=json.loads((V/'ladders'/('_'.join(spec['pair'])+'.json')).read_text('utf8'))", "book=__import__('journal').read_state(V/'ladders'/('_'.join(spec['pair'])+'.json'))")
    s['recover_lost_completed_effect.py']=recovery
    for n,src in s.items():compile(src,n,'exec')
    return s


def install_exact_ceiling(module):
    """After original verifier pin check, only numerical metadata memoized."""
    from proofs import LocalProofs, template_ceiling
    module.verify_contract()
    cache=LocalProofs(hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest())
    module.source_ceiling=template_ceiling(module.source_ceiling,cache)
    return cache


def install_clock(module):
    from proofs import LocalProofs, clock_wrapper
    cache=LocalProofs(hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest())
    original=module.shared_clock
    # Caller should apply to source invariant arithmetic *only*, not globally
    # patch a stock module where inspect.getsource pins depend on the function.
    return clock_wrapper(original,cache),cache


def hot_sources(sealed, headroom):
    """Delay duplicate release only in original readable scope, bounded to
    five exact restored files. Pressure drains before original pack/admission.
    Every actual release still executes the full original guarded function.
    """
    sealed=one(sealed,"        while len(_restored)>5:_restored.popitem(last=False)",
        "        while len(_restored)>5:\n         oldest=next(iter(_restored));retire_restored(oldest)\n         if oldest in _restored:_restored.pop(oldest,None)")
    sealed=one(sealed,"    retire_restored(key)\n  def close(self):", "    if key in _restored:_restored.move_to_end(key)\n  def close(self):")
    sealed=one(sealed,"  if _open:raise RuntimeError('A sealed audio reader survived its owning scope')", "  if _open:raise RuntimeError('A sealed audio reader survived its owning scope')\n  drain_closed()")
    sealed += "\n\ndef drain_closed():\n for key in list(_restored):\n  if not _open.get(key):retire_restored(key)\n"
    headroom=one(headroom," if snapshot==_last_version:return\n began=time.monotonic();_media.slot.verify()", " if snapshot==_last_version:return\n __import__('sealed_input_archives').drain_closed()\n began=time.monotonic();_media.slot.verify()")
    compile(sealed,'isolated-sealed-input.py','exec');compile(headroom,'isolated-headroom.py','exec')
    return sealed,headroom


def analysis_source(src):
    # Build the index immediately after the original prepared bytes/hash have
    # been established. A resumed prepared marker opens the same index key.
    src=one(src,"   prepared.update(made);write('records.json',accepted);write('prepared.json',prepared)",
        "   from percussion_index import persist_prepared\n   persist_prepared(V,made[identity],witness['sha256'],lease=lease,admission=admission,session=session)\n   prepared.update(made);write('records.json',accepted);write('prepared.json',prepared)")
    compile(src,'isolated-analysis.py','exec');return src
