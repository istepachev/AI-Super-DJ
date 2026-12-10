"""Retire only this programme's redundant deck audio after a verified premix."""
from pathlib import Path


def retire_completed_pcm(programme_root, work, rendered, *, analysis_root=None):
    from .checkpoints import verify_premix
    from .execution import current
    from .storage import write_json
    from .storage_budget import validate_storage_path

    root = Path(programme_root).resolve(strict=True)
    work = Path(work).resolve(strict=True)
    if root.parent.name != 'programme' or not root.name.startswith('run-') or not work.is_relative_to(root):
        raise ValueError('Retirement requires the run-owned programme workspace')
    validate_storage_path(root)
    proof = verify_premix(work/'premix.wav', rendered)
    targets = [root/'prepared', *(attempt/'render' for attempt in root.glob('attempt-*') if attempt.is_dir())]
    if analysis_root is not None:
        base = Path(analysis_root).resolve(strict=True)
        if base != root.parent.parent / 'analysis-checkpoint':
            raise ValueError('Analysis audio does not belong to this programme')
        targets.append(base/'vocals')
    retired = _retire_waveforms(root.parent.parent, targets)
    receipt = {'premix_witness': proof, 'retired': retired,
               'retired_bytes': sum(item['bytes'] for item in retired)}
    write_json(work/'retired_programme_pcm.json', receipt)
    if current():
        current().metrics['programme_retired_pcm'] = {'files': len(retired), 'bytes': receipt['retired_bytes']}
    return receipt


def retire_rolling_analysis(work, analysis_root, rendered):
    from .checkpoints import verify_premix

    work = Path(work).resolve(strict=True)
    analysis_root = analysis_root.resolve(strict=True)
    if analysis_root == work/'analysis-checkpoint':
        owner = work
    elif work.name.startswith('route-') and analysis_root == work.parent/'analysis-checkpoint':
        owner = work.parent
    else:
        raise ValueError('Analysis audio does not belong to this set')
    verify_premix(work/'premix.wav', rendered)
    return _retire_waveforms(owner, [analysis_root/'vocals'])


def _retire_waveforms(boundary, targets):
    from .storage_budget import validate_storage_path

    retired = []
    for folder in targets:
        if not folder.is_dir():
            continue
        resolved = folder.resolve(strict=True)
        if not resolved.is_relative_to(boundary) or resolved != folder:
            raise ValueError('Programme artifact directory escaped the run')
        for path in folder.rglob('*'):
            if path.suffix.lower() not in {'.wav', '.f32', '.pcm'} or not path.is_file():
                continue
            absolute = path.resolve(strict=True)
            if absolute != path or not absolute.is_relative_to(resolved):
                raise ValueError('Programme audio artifact escaped the run')
            validate_storage_path(absolute)
            size = absolute.stat().st_size
            absolute.unlink()
            retired.append({'path': str(absolute), 'bytes': size})
    return retired
