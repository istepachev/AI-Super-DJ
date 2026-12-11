"""Retain a completed premix for finishing; never certify or publish it here."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib
import json
from uuid import uuid4
import numpy as np
import soundfile as sf


def _read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def verify_premix(path,rendered):
    proof=rendered.get('assembly_verification') or {}
    if proof.get('verified')is not True:raise ValueError('No complete assembly witness')
    digest=hashlib.sha256();frames=0
    with sf.SoundFile(path) as stream:
        if (stream.frames!=rendered['total_frames'] or stream.samplerate!=rendered['sample_rate']
                or stream.channels!=rendered['channels'] or stream.subtype!='FLOAT'):
            raise ValueError('Premix geometry differs from its completed render')
        for block in stream.blocks(blocksize=262144,dtype='float32',always_2d=True):
            if not np.isfinite(block).all():raise ValueError('Premix contains invalid samples')
            digest.update(np.asarray(block,dtype='<f4').tobytes());frames+=len(block)
    if frames!=proof['frames'] or digest.hexdigest()!=proof['pcm_sha256']:
        raise ValueError('Premix differs from its assembly witness')
    return {'frames':frames,'pcm_sha256':digest.hexdigest()}


def preserve_completed_render(work,destination,*,reason,finishing_options=None):
    """Move complete accepted premix out of soon-to-close scratch, without a copy.

    This is a finishing checkpoint, not a delivered set. Final mastered rhythm,
    lossless encoding, every decoded sample and publication still need checking.
    The original context and all diagnostics are retained as metadata.
    """
    from .storage import write_json
    from .storage_budget import validate_storage_path
    from .execution import current
    work,destination=Path(work).resolve(),Path(destination).resolve()
    validate_storage_path(work);validate_storage_path(destination)
    session=current()
    forbidden=[work]
    if session:
        if session.model_running or session.audio_busy:raise RuntimeError('Cannot retain finishing input during active worker use')
        forbidden.extend([session.work.resolve(),session.root.resolve()])
    if any(destination==root or destination.is_relative_to(root) for root in forbidden):
        raise ValueError('Finishing checkpoint must survive scratch cleanup')
    source=work/'premix.wav';rendered=_read(work/'render.json')
    checked=verify_premix(source,rendered)
    names=('render.json','effective_plan.json','effective_records.json','prepared.json')
    if session:
        # Only metadata is duplicated; the complete PCM is moved in place.
        session.work_budget.check(additional=3*sum((work/name).stat().st_size for name in names if (work/name).is_file())+65536)
    directory=destination/('finishing-'+uuid4().hex)
    directory.mkdir(parents=True,exist_ok=False)
    if directory.stat().st_dev!=source.stat().st_dev:
        raise ValueError('Finishing retention requires an in-place same-volume move')
    metadata={};retained_metadata={}
    for name in names:
        path=work/name
        if path.is_file():
            raw=path.read_bytes();value=json.loads(raw.decode('utf-8-sig'))
            write_json(directory/name,value);metadata[name]=hashlib.sha256(raw).hexdigest()
            retained_metadata[name]=hashlib.sha256((directory/name).read_bytes()).hexdigest()
    target=directory/'premix.wav'
    receipt={'schema':'superdj-finishing-checkpoint-v1','preserved':False,
        'created':datetime.now(timezone.utc).isoformat(),'reason':str(reason),
        'original_work':str(work),'premix':str(target),'source_metadata_sha256':metadata,
        'retained_metadata_sha256':retained_metadata,
        'assembly_witness':checked,'delivered':False,
        'finishing_options':dict(finishing_options or {}),
        'scope':'Completed assembly only; mastering and independent final/export checks remain required.'}
    write_json(directory/'receipt.json',receipt)
    # There is no intermediate audio copy and no deletion of any other context.
    source.replace(target)
    receipt['preserved']=True
    write_json(directory/'receipt.json',receipt)
    if session:session.metrics['finishing_checkpoint']=str(directory/'receipt.json')
    return directory/'receipt.json'


def load_finishing_checkpoint(receipt_path):
    """Check retained PCM again before any future finishing attempt."""
    receipt_path=Path(receipt_path).resolve();receipt=_read(receipt_path)
    from .storage_budget import validate_storage_path
    validate_storage_path(receipt_path)
    if receipt.get('schema')!='superdj-finishing-checkpoint-v1':raise ValueError('Unknown finishing checkpoint')
    premix=Path(receipt['premix']).resolve()
    if premix.parent!=receipt_path.parent:raise ValueError('Premix escaped its checkpoint')
    for name,digest in receipt['retained_metadata_sha256'].items():
        if Path(name).name!=name:raise ValueError('Invalid checkpoint metadata path')
        if hashlib.sha256((receipt_path.parent/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Checkpoint metadata changed')
    rendered=_read(receipt_path.parent/'render.json')
    checked=verify_premix(premix,rendered)
    if checked!=receipt['assembly_witness']:raise ValueError('Checkpoint witness changed')
    return {'receipt':receipt,'premix':premix,'rendered':rendered}


def _verified_export_result(receipt_path,receipt,*,manifest=None,bypass_highpass):
    """Bind verified exports before publication, then reuse only exact files."""
    from .storage import write_json
    from .execution import sha256
    from .storage_budget import validate_storage_path
    path=receipt_path.parent/'verified_exports.json'
    if manifest is not None:
        files={}
        for extension,item in manifest['exports'].items():
            target=Path(item['path']).resolve(strict=True)
            validate_storage_path(target)
            files[str(target)]=sha256(target)
        write_json(path,{'manifest':manifest,'files':files,'bypass_highpass':bypass_highpass})
        receipt['verified_exports_sha256']=sha256(path)
        write_json(receipt_path,receipt)
        return manifest
    if 'verified_exports_sha256' not in receipt:return None
    if sha256(path)!=receipt['verified_exports_sha256']:raise ValueError('Verified export metadata changed')
    value=_read(path)
    if value['bypass_highpass']!=bypass_highpass:raise ValueError('Verified exports use different mastering options')
    for filename,digest in value['files'].items():
        target=Path(filename).resolve(strict=True);validate_storage_path(target)
        if sha256(target)!=digest:raise ValueError('Verified export changed before publication')
    return value['manifest']


def finish_checkpoint(receipt_path,*,bypass_highpass=None,replay_pcm=False,compressed_pcm=False,before_publish=None):
    """Run only mastering/final checks/export/publication from a checked premix.

    No source analysis, preparation, sequencing or deck renderer is called.
    A failed finish keeps the checkpoint outside the closing execution scratch.
    """
    from .cues import runtime_config
    from .storage import write_json,private_path
    from .execution import execution,phase
    from .adapters import master_set
    from .finishing import finish_verified
    from .delivery import make_cue,publish_pair
    from .history import register_manifest,import_cue_folder,write_text_index
    from .reporting import write_performance
    receipt_path=Path(receipt_path).resolve();state=load_finishing_checkpoint(receipt_path)
    options=state['receipt']['finishing_options'];runtime=runtime_config()
    if not {'name','output','target_lufs','mp3'}<=options.keys():
        raise ValueError('Checkpoint lacks original finishing parameters')
    if type(compressed_pcm) is not bool or compressed_pcm and (not replay_pcm or options['mp3']):
        raise ValueError('Compressed finishing requires replay mastering and FLAC-only delivery')
    name=options['name']
    if not name or Path(name).name!=name or any(c in name for c in '/\\:'):
        raise ValueError('Invalid retained output name')
    if bypass_highpass is None:bypass_highpass=options.get('bypass_highpass',False)
    if type(bypass_highpass)is not bool:raise ValueError('Explicit boolean mastering option required')
    output=private_path(options['output'])
    from .storage_budget import StorageLimitError,validate_storage_path
    validate_storage_path(output)
    output.mkdir(parents=True,exist_ok=True)
    records=_read(receipt_path.parent/'effective_records.json')
    plan=_read(receipt_path.parent/'effective_plan.json')
    prepared=_read(receipt_path.parent/'prepared.json')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f')
    session=None
    try:
        with execution(scratch_root=runtime.get('scratch_root')) as session:
            session.metrics['scope']='finishing from a completed verified premix; not a cold build'
            with phase('verified_exports_restore_wall'):
                manifest=_verified_export_result(receipt_path,state['receipt'],bypass_highpass=bypass_highpass)
            if manifest is None:
                master=session.work/('master.flac' if compressed_pcm else 'master.wav')
                from .resources import admit_master
                compression = {'compressed_pcm': True} if compressed_pcm else {}
                session.metrics['master_admission']=admit_master(state['rendered']['total_frames'],
                    state['rendered']['sample_rate'],state['rendered']['channels'],
                    bypass_highpass=bypass_highpass,replay_pcm=replay_pcm,**compression)
                with phase('mastering_wall'):
                    mastered=master_set(state['premix'],master,session.work,bitwize=options.get('bitwize') or runtime['bitwize'],
                        git=options.get('git') or runtime.get('git','git'),target_lufs=options['target_lufs'],ceiling_db=-1.5,
                        bypass_highpass=bypass_highpass,replay_pcm=replay_pcm,**compression)
                export_limit = {}
                if compressed_pcm:
                    proof = mastered.get('provenance', {}).get('bounded_master', {}).get('compressed_private_master')
                    if proof:
                        export_limit['compressed_master_proof'] = proof
                    from shutil import disk_usage

                    remaining = session.work_budget.maximum - session.work_budget.check()
                    # The stock FFmpeg muxer can slightly exceed its -fs
                    # threshold. Keep room for that, QA logs and receipts.
                    admitted = min(remaining, disk_usage(output).free) - 8*1024**2
                    if admitted <= 0:
                        raise StorageLimitError('No admitted extent for the verified final FLAC')
                    export_limit['maximum_flac_bytes'] = admitted
                with phase('finalization_wall'):
                    mastered['rhythm_preservation'],exports=finish_verified(state['premix'],master,state['rendered'],output,name,
                        ffmpeg=options.get('ffmpeg') or runtime.get('ffmpeg','ffmpeg'),
                        ffprobe=options.get('ffprobe') or runtime.get('ffprobe','ffprobe'),
                        mp3=options['mp3'],overwrite=options.get('overwrite',False),**export_limit)
                if compressed_pcm:
                    # Promotion can share a verified inode. Release the private
                    # name before the next accounting pass counts both names.
                    final = Path(exports['flac']['path'])
                    if final != master and final.parent == output and final.samefile(master):
                        master.unlink()
                    session.check_storage()
                manifest={'schema_version':1,'created_utc':datetime.now(timezone.utc).isoformat(),
                    'selection_and_analysis':records,'plan':plan,'preparation':prepared,'render':state['rendered'],
                    'mastering':mastered,'exports':exports,'resumed_finishing_checkpoint':str(receipt_path),
                    'listening_review':'pending human audition; finishing does not rerender the programme'}
                _verified_export_result(receipt_path,state['receipt'],manifest=manifest,bypass_highpass=bypass_highpass)
                # The verified export is now the durable publication input.
                # Release the session-owned master before copying that export.
                master.unlink(missing_ok=True)
            else:session.count('verified_exports_reused')
            names={row['id']:Path(row['path']).stem for row in records}
            lines=['AI Super DJ — timed playlist','']
            for index,track in enumerate(state['rendered'].get('tracks',[]),1):
                seconds=int(float(track.get('start_seconds',track.get('start_s',0))))
                lines.append(f"{index:02}. {seconds//3600:02}:{seconds%3600//60:02}:{seconds%60:02}  {names[track['id']]}")
            (output/(name+'_tracklist.txt')).write_text('\n'.join(lines)+'\n',encoding='utf-8')
            cue=make_cue(manifest)
            if runtime.get('delivery_root'):
                if before_publish is not None:
                    before_publish(records, plan, manifest)
                manifest['delivery']=publish_pair(manifest['exports']['flac']['path'],cue,runtime['delivery_root'])
            write_json(output/(name+'_manifest.json'),manifest)
            registered=register_manifest(manifest,manifest_path=output/(name+'_manifest.json'))
            if registered['registered'] and runtime.get('delivery_root'):
                import_cue_folder(runtime['delivery_root']);write_text_index(runtime['delivery_root'])
            receipt=state['receipt'];receipt.update(delivered=True,completed=datetime.now(timezone.utc).isoformat(),
                completed_manifest=str(output/(name+'_manifest.json')))
            write_json(receipt_path,receipt)
            return manifest
    finally:
        if session is not None:
            write_performance(output/('performance_finishing_'+stamp+'.json'),session.metrics)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Finish a retained premix without rendering tracks again')
    parser.add_argument('receipt',type=Path)
    parser.add_argument('--bypass-highpass',action='store_true',default=None)
    parser.add_argument('--replay-pcm',action='store_true')
    parser.add_argument('--compressed-pcm',action='store_true')
    args=parser.parse_args()
    result=finish_checkpoint(args.receipt,bypass_highpass=args.bypass_highpass,replay_pcm=args.replay_pcm,
                             compressed_pcm=args.compressed_pcm)
    print('Completed: '+str(result.get('delivery',{}).get('flac') or result['exports']['flac']['path']))
