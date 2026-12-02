"""Fail-closed routing at durable programme boundaries, no producer here.

A controller may call only the indicated original stage. In particular an
invalid completed-result or premix witness is a service failure, not a reason
to enter planning or DSP. A new task has its own root and request. This module
does not manufacture an authority, retry a failed child, or modify a receipt.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import re


class InvalidCheckpoint(RuntimeError):
    pass


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def rd(path):
    return json.loads(Path(path).read_text('utf-8-sig'))


@dataclass(frozen=True)
class Decision:
    stage: str
    reason: str
    checkpoint: str | None = None


def choose(*, has_result, has_premix, has_retirement, has_assembly,
           has_selected, has_preparation):
    # Presence of a higher durable checkpoint does not imply validity. The
    # caller must run its original verifier and stop on any mismatch.
    if has_result:
        return Decision('COMPLETE_VERIFY','Existing result must be verified; no further producer')
    if has_premix:
        return Decision('FINISH_ONLY','Original premix checkpoint; source stages forbidden')
    if has_retirement:
        raise InvalidCheckpoint('A source retirement exists without its completed premix; source rendering is forbidden')
    if has_assembly:
        return Decision('ASSEMBLY_ONLY','All original native and overlap evidence has a committed assembly checkpoint')
    if has_selected:
        return Decision('CONTINUE_LADDER','Use the same saved order, receipts, and consumed attempt slots')
    if has_preparation:
        return Decision('PLAN','Use existing checked source preparation')
    return Decision('PREPARE','No completed source preparation')


def decision(root):
    root=Path(root).resolve(strict=True)
    names={'has_result':'RESULT.json','has_premix':'complete_premix_checkpoint.json',
           'has_retirement':'COMPLETED_SOURCE_AUDIO_RETIREMENT.json','has_assembly':'ASSEMBLY_READY_CHECKPOINT.json',
           'has_selected':'selected_plan.json','has_preparation':'PREPARATION_COMPLETE.json'}
    # Do not let an ambiguous file/directory stand in for a valid checkpoint.
    flags={}
    for k,n in names.items():
        p=root/n
        if p.exists() and (not p.is_file() or p.resolve()!=p):
            raise InvalidCheckpoint('Invalid checkpoint path: '+n)
        flags[k]=p.is_file()
    flags['has_retirement']=flags['has_retirement'] or (root/'POSTPREMIX_V3_RETIREMENT.json').is_file()
    return choose(**flags)


def verify_delivery(root, *, allow_private_diagnostic=False):
    root=Path(root).resolve(strict=True);result=rd(root/'RESULT.json');request=rd(root/'BUILD_REQUEST.json')
    if result.get('ready') is not True:raise InvalidCheckpoint('Existing result is not ready')
    order=request['source_order'];manifest=Path(result['manifest']).resolve(strict=True)
    if not manifest.is_relative_to(root/'result'):raise InvalidCheckpoint('Result manifest escaped private output')
    m=rd(manifest);render=m['render'];flac=m['exports']['flac'];delivery=m['delivery']
    if not (result['original_source_order']==order==render['order']==[t['id']for t in render['tracks']]):raise InvalidCheckpoint('Source order changed')
    if not (render['assembly_verification']['verified'] is True and flac['full_decode_ok'] is True and flac['bits_per_raw_sample']==24 and flac['master_pcm_verification']['verified'] is True and m['mastering']['rhythm_preservation']['verified'] is True):
        raise InvalidCheckpoint('Original final checks are not complete')
    audio=Path(result['flac']);cue=Path(result['cue'])
    if audio!=Path(delivery['flac'])or cue!=Path(delivery['cue']):raise InvalidCheckpoint('Delivery paths changed')
    if not(audio.is_file()and cue.is_file()):
        # A file subsequently moved or removed by the user must never cause a
        # fresh render or automatic republication. A diagnostic may check only
        # the retained exact private export, explicitly labelling this fact.
        if not allow_private_diagnostic:raise InvalidCheckpoint('Delivered file is missing; preserve the verified private export, do not render or republish automatically')
        audio=Path(flac['path']);cue=audio.with_suffix('.cue')
        if not(audio.is_relative_to(root/'result')and cue.is_relative_to(root/'result')):raise InvalidCheckpoint('Private export escaped task')
    audio=audio.resolve(strict=True);cue=cue.resolve(strict=True)
    if sha(audio)!=result['sha256']:raise InvalidCheckpoint('Delivered FLAC bytes changed')
    lines=cue.read_text('utf-8-sig').splitlines()
    files=[re.fullmatch(r'\s*FILE\s+"([^"\r\n]+)"\s+WAVE\s*',line)for line in lines if line.lstrip().startswith('FILE ')]
    tracks=[re.fullmatch(r'\s*TRACK\s+([0-9]+)\s+AUDIO\s*',line)for line in lines if line.lstrip().startswith('TRACK ')]
    if len(files)!=1 or files[0] is None or files[0].group(1)!=audio.name or len(tracks)!=len(order)or any(x is None or int(x.group(1))!=i+1 for i,x in enumerate(tracks)):
        raise InvalidCheckpoint('Delivered CUE file or chapter count changed')
    indices=[re.fullmatch(r'\s*INDEX 01 ([0-9]+):([0-9]{2}):([0-9]{2})\s*',line)for line in lines if line.lstrip().startswith('INDEX 01 ')]
    ticks=[round(t['start_seconds']*75)for t in render['tracks']]
    if len(indices)!=len(ticks)or any(x is None or int(x.group(2))>=60 or int(x.group(3))>=75 or int(x.group(1))*4500+int(x.group(2))*75+int(x.group(3))!=tick for x,tick in zip(indices,ticks)):
        raise InvalidCheckpoint('Delivered CUE positions changed')
    return {**result,'checked_private_only':audio!=Path(result['flac']).resolve()}


def verify_premix(root):
    root=Path(root).resolve(strict=True);marker=rd(root/'complete_premix_checkpoint.json');request=rd(root/'BUILD_REQUEST.json')
    p=Path(marker['receipt']).resolve(strict=True)
    if not p.is_relative_to(root/'retained_finishing'):raise InvalidCheckpoint('Premix receipt escaped task')
    from superdj.checkpoints import load_finishing_checkpoint
    state=load_finishing_checkpoint(p);r=state['rendered'];order=request['source_order']
    if not r['assembly_verification']['verified']or r['order']!=order or [x['id']for x in r['tracks']]!=order or len(r['transitions'])!=len(order)-1:
        raise InvalidCheckpoint('Premix does not match the ordered programme')
    return state


def already_delivered(root):
    """Early driver gate: verify actual delivered bytes, or do not run again."""
    if decision(root).stage!='COMPLETE_VERIFY':return None
    return verify_delivery(root)


def verify_frozen_overlay(root,packet):
    """New bootstrap must freeze every staged source and compact descriptor."""
    root=Path(root).resolve(strict=True);marker=root/'V3_CODE_READY.json';manifest=rd(marker)
    if manifest.get('source_only') is not True:raise InvalidCheckpoint('Missing reviewed V3 code staging marker')
    frozen={str(Path(x['path']).resolve()):x['sha256']for x in packet['files']}
    if frozen.get(str(marker))!=sha(marker):raise InvalidCheckpoint('V3 staging marker is not frozen by the task packet')
    for leaf,h in manifest['manifest'].items():
        p=root/leaf
        if p.resolve()!=p or not p.is_relative_to(root)or frozen.get(str(p))!=h or sha(p)!=h:raise InvalidCheckpoint('V3 code was omitted or changed: '+leaf)


def prefix_scope(root):
    """Existing sealed-prefix contract, or the genuinely unsealed new task.

    Never synthesize a prefix for missing/retired evidence. The no-op scope is
    used only before any such source/voice retirement has been committed.
    """
    from contextlib import nullcontext
    import sealed_voice_regions,sealed_source_inputs
    root=Path(root);voice=root/'SEALED_VOICE_REGION_CAPTURE.json';source=root/'SEALED_SOURCE_INPUT_RETIREMENT.json'
    if voice.is_file()and source.is_file():
        seal=sealed_voice_regions.Seal(root,rd(voice));history=sealed_source_inputs.History(root,rd(source),seal)
        seal.history=history;sealed_source_inputs.configure(history);return seal,history
    if voice.exists()or source.exists()or any(root.glob('SEALED_VOICE_ESTIMATE_RETIREMENT_*.jsonl'))or any(root.glob('SEALED_SOURCE_INPUT_RETIREMENT_*.jsonl')):
        raise InvalidCheckpoint('Incomplete sealed prefix; historical source audio cannot be guessed')
    class Unsealed:
        def is_pair(self,*a):return False
        def is_source(self,*a):return False
        def is_retired(self,*a):return False
        def verify_plan(self,*a):return None
        def installed(self,*a):return nullcontext()
        def stop(self,*a):raise InvalidCheckpoint('Unexpected sealed-prefix access in a new task')
        def passed_overlap(self,*a):self.stop()
    class OriginalHistory:
        def installed(self,*a):return nullcontext()
        def physical_signature(self,fn,*a,**kw):return fn(*a,**kw)
    sealed_source_inputs.configure(None);return Unsealed(),OriginalHistory()
