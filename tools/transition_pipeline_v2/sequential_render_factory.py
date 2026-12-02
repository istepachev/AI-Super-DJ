"""Use the frozen renderer's unchanged production/QA and a bounded assembly reader."""
import ast,copy,hashlib,os
from contextlib import contextmanager
from pathlib import Path


def transformed(original):
    fn=copy.deepcopy(original);assembly=None
    for node in fn.body:
        if isinstance(node,ast.Try)and any(isinstance(x,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='predicted_frames'for t in x.targets)for x in node.body):
            if assembly is not None:raise RuntimeError('Ambiguous stock assembly boundary')
            assembly=node
    if assembly is None:raise RuntimeError('Stock assembly boundary changed')
    original_assembly=copy.deepcopy(assembly)
    # previous_vocal is bookkeeping only in the final assembly. It must not
    # reach arithmetic, quality checks, or another reader.
    reads=[x for x in ast.walk(assembly)if isinstance(x,ast.Name)and x.id=='previous_vocal'and isinstance(x.ctx,ast.Load)]
    if reads:raise RuntimeError('Final assembly now consumes previous vocal data')
    class Replace(ast.NodeTransformer):
        readers=0;voices=0
        def visit_Call(self,n):
            if isinstance(n.func,ast.Attribute)and isinstance(n.func.value,ast.Name)and n.func.value.id=='sf'and n.func.attr=='SoundFile'and len(n.args)==1 and not n.keywords:
                expression=ast.unparse(n.args[0])
                if expression in ("clip['audio_path']","overlap_files[position - 1]['path']","clip['aligned_vocal_path']"):
                    self.readers+=1;return ast.copy_location(ast.Call(func=ast.Name(id='SEQUENTIAL_OPEN_WAV',ctx=ast.Load()),args=n.args,keywords=[]),n)
            return self.generic_visit(n)
        def visit_If(self,n):
            if ast.unparse(n.test)=="clip.get('aligned_vocal_path')":
                self.voices+=1;n.test=ast.parse("clip.get('aligned_vocal_path') and not SEALED_VOICE_RETIRED(clip['aligned_vocal_path'])",mode='eval').body
            return self.generic_visit(n)
    t=Replace();t.visit(assembly)
    if(t.readers,t.voices)!=(3,1):raise RuntimeError('Original ordered assembly input seams changed')
    # Prove unchanged entire renderer outside that one ordered assembly block.
    mock=copy.deepcopy(fn);idx=fn.body.index(assembly);mock.body[idx]=original_assembly
    if ast.dump(mock)!=ast.dump(original):raise RuntimeError('Nonassembly algorithm unexpectedly changed')
    return ast.fix_missing_locations(fn)


def load(factory,plan,mix,seal,media):
    original=factory.load(plan,mix);fn=transformed(factory.FN);text=ast.unparse(fn)+'\n';path=Path(factory.GENERATED).with_name('frozen_render_sequential.py')
    if not path.is_file()or path.read_text('utf8')!=text:
        media.slot.verify();media.admission('sequential_assembly_code_snapshot',dict(maximum_new_bytes=len(text.encode('utf8'))+65536,peak_ram_bytes=16*1024**2,finishing_bytes=0))
        q=path.with_suffix('.new');q.write_text(text,encoding='utf8');os.replace(q,path)
    @contextmanager
    def open_wav(logical):
        import soundfile as sf,result_archive
        from checked_archive_reader import read
        p=Path(logical);row=result_archive.rd().get(str(p))
        if not p.is_file()and row is not None:
            with read(str(p),row['sha256'],media)as f:yield f
        else:
            with sf.SoundFile(p)as f:yield f
    ns=dict(original.__globals__,SEQUENTIAL_OPEN_WAV=open_wav,SEALED_VOICE_RETIRED=seal.is_retired)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),ns)
    return ns['render_plan'],path
