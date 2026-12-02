"""Historical exact region identities for a completed, immutable prefix.

The removed files are *aligned vocal estimates*, not the native programme
mixture or accepted overlap. The old mix key is still computed with the same
exact sample-region hash. Unknown regions, changed native inputs, or a prefix
cache miss stop before a producer. This is not a generic missing-file fallback.
"""
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import hashlib,json


def retired_files(root):
    """Only committed intentional estimate retirements, not lost artifacts."""
    root=Path(root);receipt=root/'SEALED_VOICE_REGION_CAPTURE.json'
    if not receipt.is_file():return{}
    raw=receipt.read_bytes();seal=json.loads(raw);digest=hashlib.sha256(raw).hexdigest();out={}
    for p in root.glob('SEALED_VOICE_ESTIMATE_RETIREMENT_*.jsonl'):
        pending={}
        for line in p.open(encoding='utf8'):
            row=json.loads(line)
            if row['event']=='before_retirement':
                if row['exact_region_receipt_sha256']!=digest or row['original_mixture_and_passed_overlaps_preserved'] is not True:raise RuntimeError('Invalid sealed estimate retirement receipt')
                pending[row['target']['archive']]=row['target']
            elif row['event']=='retired_aligned_vocal_estimate':
                target=pending.pop(row['archive']);assert row['bytes']==target['bytes']
                for logical,witness in target['rows'].items():
                    assert seal['retired_voice_files'][logical]==witness and not Path(logical).is_file()
                    out[logical]=witness['sha256']
    if set(out)!=set(seal['retired_voice_files']):raise RuntimeError('Incomplete estimate retirement; reconcile before source rendering')
    return out


def binding(plan,rows,files,selected,methods,count):
    from native_store import plain
    ids=plan['order'][:count+1];pairs=list(zip(plan['order'][:count+1],plan['order'][1:count+2]));pairs=[p for p in pairs if p in selected]
    def section(value):
        return {k:v for k,v in value.items()if not k.startswith('predicted_') and k!='source_span_seconds'}
    return plain(dict(order=plan['order'],records=[r for r in rows if r['id']in ids],prepared={i:files[i]for i in ids},sections={i:section(plan['sections'][i])for i in ids},edges=plan['edges'][:count+1],selected=[dict(pair=list(p),node=selected[p],method=methods[p])for p in pairs]))


class Seal:
    def __init__(self,root,receipt):
        self.root=Path(root);self.receipt=receipt;self.count=receipt['count'];self.source_ids=set(receipt['source_ids']);self.pairs={tuple(x)for x in receipt['sealed_pairs']};self.voices=receipt['voices'];self.retired=receipt['retired_voice_files']
        path=self.root/'SEQUENTIAL_PREFIX_MAP.json'
        with path.open('rb')as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==receipt['map_sha256']
        mapping=json.loads(path.read_text('utf8'));self.expected={p['identity']:p for p in mapping['pieces'][:self.count]};self.edges={tuple(e['pair']):e for e in mapping['edges'][:self.count]}
    def stop(self,why):
        from superdj_rebuild.errors import ServiceBlocked
        raise ServiceBlocked('Sealed accepted prefix: '+why,producer_started=False)
    def verify_plan(self,plan,rows,files,search):
        if binding(plan,rows,files,search.selected,search.methods,self.count)!=self.receipt['binding']:self.stop('immutable completed prefix dependency changed')
    def is_retired(self,path):return bool(path and str(Path(path))in self.retired)
    def is_source(self,identity):return identity in self.source_ids
    def is_pair(self,pair):return tuple(pair)in self.pairs
    def validate_native(self,item):
        clip=item['value']['clip'];paths=[p for p in item['files'] if self.is_retired(p)]
        if self.is_source(clip['id']):
            p=self.expected[clip['id']]
            if clip['audio_path']!=p['audio'] or clip['output_frames']!=p['frames'] or item['files'].get(clip['audio_path'])!=p['audio_sha256']:self.stop('native result differs from the actual accepted segment')
        if not paths:return item
        if len(paths)!=1 or not self.is_source(clip['id']):self.stop('retired estimate used by an unsealed native context')
        path=paths[0];v=self.voices.get(path)
        if (not v or clip.get('aligned_vocal_path')!=path or clip['id']!=v['source'] or
            clip['audio_path']!=v['audio_path'] or clip['output_frames']!=v['declared_frames'] or
            item['files'][path]!=v['file_sha256'] or item['files'].get(v['audio_path'])!=v['audio_sha256']):self.stop('retired estimate does not match the actual sealed native deck')
        filtered={**item,'files':{p:h for p,h in item['files'].items()if p!=path}}
        return filtered
    def region(self,path,frames,side,declared_frames):
        row=self.voices.get(str(Path(path)))
        if not row or declared_frames!=row['declared_frames']:self.stop('retired estimate in a different native timeline')
        value=row['regions'].get(str(side)+':'+str(frames))
        if value is None:self.stop('unmeasured region of a retired estimate; no new blend permitted')
        return deepcopy(value)
    def passed_overlap(self,search,pair,value):
        e=self.edges[tuple(pair)];accepted=search._book(pair).state['accepted']
        if not accepted or value['pcm_sha256']!=e.get('pcm_sha256') or accepted['checks']['pcm_sha256']!=e.get('pcm_sha256') or value['path']!=e.get('path') or value['transition']['overlap_frames']!=e['frames']:
            self.stop('retained overlap differs from the verified segment')

    @contextmanager
    def installed(self,search):
        from native_store import NativeStore
        from echo_store import EchoStore
        import readonly_native
        old_region=EchoStore.region;old_valid=NativeStore.valid;old_lookup=readonly_native.lookup_signature;old_select=search._select
        seal=self
        def region(store,path,frames,side,declared_frames):
            if seal.is_retired(path):
                if Path(path).exists():seal.stop('retired estimate unexpectedly reappeared')
                return seal.region(path,frames,side,declared_frames)
            return old_region(store,path,frames,side,declared_frames)
        def valid(store,item):return old_valid(store,seal.validate_native(item))
        def lookup(store,sig):
            item=store.success.get(sig)
            if not item:return old_lookup(store,sig)
            if not any(seal.is_retired(p)for p in item['files']):
                seal.validate_native(item);return old_lookup(store,sig)
            filtered=seal.validate_native(item)
            import result_archive as archive
            for p,h in filtered['files'].items():
                if Path(p).is_file():actual=store.session.digest(p)
                else:
                    row=archive.rd().get(str(Path(p)))
                    if row is None or row.get('verified_full_original_bytes')is not True:seal.stop('remaining accepted native artifact missing')
                    actual=store.session.digest(p)
                if actual!=h:seal.stop('remaining accepted native artifact changed')
            store.last_checked[item['value']['clip']['id']]=(sig,item)
            return deepcopy(item['value'])
        def select(plan,rows,files,pair,folder,controls):
            if seal.is_pair(pair):seal.stop('attempt to reopen a completed prefix pair')
            return old_select(plan,rows,files,pair,folder,controls)
        EchoStore.region=region;NativeStore.valid=valid;readonly_native.lookup_signature=lookup;search._select=select
        try:yield
        finally:
            EchoStore.region=old_region;NativeStore.valid=old_valid;readonly_native.lookup_signature=old_lookup;search._select=old_select
