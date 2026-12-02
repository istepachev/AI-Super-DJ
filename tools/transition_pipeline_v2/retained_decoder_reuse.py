"""Import one exact already decoded raw file into the new session memo.

The earlier dispatch record is left unchanged. Its actual ended OS identity
and byte-verified native PCM are checked; no successful exit is invented.
The stock decoded_artifact() memo-hit SHA check is still executed.
"""
from pathlib import Path
import json,hashlib,time,os
V=Path(__file__).resolve().parent

def sha(path):
    with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()

def install(session,lease):
    for path in (V/'RETAINED_DECODER_CONTINUATION.json',V/'RETAINED_DECODER_CONTINUATION_EPOCH18.json',V/'RETAINED_DECODER_CONTINUATION_EPOCH20.json',V/'RETAINED_DECODER_CONTINUATION_EPOCH32.json'):
        if path.is_file():_install_one(session,lease,path)

def _install_one(session,lease,path):
    spec=json.loads(path.read_text('utf8'))
    from birth_observer import BirthFirstWindows
    from superdj.audio import DECODER_VERSION
    from superdj.execution import key_for
    lease.verify();observer=BirthFirstWindows()
    if not observer.finished(spec['original_owner'])or not observer.finished(spec['original_process'])or sha(spec['original_dispatch'])!=spec['original_dispatch_sha256']:raise RuntimeError('Previous decoder owner/dispatch proof changed')
    if not spec['actual_complete_container_data_verified']or sha(spec['decoder'])!=spec['decoder_sha256']:raise RuntimeError('Previous exact decoder proof changed')
    source=Path(spec['source']);raw=Path(spec['canonical_decoded'])
    if not source.is_relative_to(V/'working')or not raw.is_relative_to(V/'working')or not raw.is_file():raise RuntimeError('Exact retained decoder path not restored')
    if session.digest(source)!=spec['source_sha256']or session.digest(raw)!=spec['decoded_sha256']or raw.stat().st_size!=spec['bytes']or spec['bytes']!=spec['frames']*8:raise RuntimeError('Exact retained decoder bytes changed')
    dependencies=dict(source=str(source),rate=48000,channels=2,decoder=spec['decoder'],format=DECODER_VERSION);key=key_for(dependencies)
    if key!=spec['key']:raise RuntimeError('Stock exact decoder dependency identity changed')
    descriptor=dict(path=str(raw),sha256=spec['decoded_sha256'],sample_rate=48000,channels=2,frames=spec['frames'],format=DECODER_VERSION)
    current=session.memo.get(('decode',key))
    if current is not None and current!=descriptor:raise RuntimeError('Conflicting current decoded memo')
    session.memo[('decode',key)]=descriptor
    # This is an evidence receipt, not a replacement dispatch ticket.
    receipt=V/path.name.replace('CONTINUATION','REUSE');value=dict(source_id=spec['source_id'],original_decoded_path=str(raw),decoded_sha256=spec['decoded_sha256'],original_dispatch_sha256=spec['original_dispatch_sha256'],exact_stock_dependency_key=key,additional_decode_processes=0,original_dispatch_unchanged=True,epoch=time.time())
    temp=receipt.with_suffix('.new')
    with temp.open('w',encoding='utf8')as f:json.dump(value,f,ensure_ascii=False,indent=2);f.flush();os.fsync(f.fileno())
    os.replace(temp,receipt)
