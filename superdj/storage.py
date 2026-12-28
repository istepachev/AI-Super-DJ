"""Small private JSON and reproducible track-selection helpers."""
from __future__ import annotations
import json
from pathlib import Path
import random
import time
from typing import Any

from .audio import AUDIO_EXTENSIONS

MEDIA = AUDIO_EXTENSIONS


def private_path(path: str | Path) -> Path:
    target = Path(path).expanduser().resolve()
    repository = Path(__file__).resolve().parents[1]
    if target == repository or repository in target.parents:
        raise ValueError("Store music and private run data outside the source repository")
    return target


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _encode_json(value: Any, *, compact: bool = False) -> bytes:
    """The exact UTF-8 bytes that the atomic writer will store.

    Ordinary reports keep their existing indentation and native newline
    convention. Compact private index records may omit insignificant spacing.
    """
    import os
    text = json.dumps(value, ensure_ascii=False, allow_nan=False,
                      **({'separators': (',', ':')} if compact else {'indent': 2}))
    return text.replace('\n', os.linesep).encode('utf-8')


def _write_json_bytes(path: str | Path, payload: bytes, *, expected_target: Path | None = None) -> Path:
    target = private_path(path)
    if expected_target is not None and target != expected_target:
        from .storage_budget import StorageLimitError
        raise StorageLimitError('Metadata destination changed during storage admission')
    target.parent.mkdir(parents=True, exist_ok=True)
    import os, tempfile
    fd, name = tempfile.mkstemp(prefix='', suffix='', dir=target.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        temporary.write_bytes(payload)
        for delay in (0.,.025,.075,.15,.3):
            if delay:time.sleep(delay)
            try:
                temporary.replace(target)
                break
            except PermissionError:
                if delay==.3:raise
    finally:
        temporary.unlink(missing_ok=True)
    return target


def write_json(path: str | Path, value: Any) -> None:
    _write_json_bytes(path, _encode_json(value))



def select_tracks(folder: str | Path, count: int, seed: int, *, history=None, allow_repeats=False) -> dict:
    source = Path(folder).expanduser().resolve(strict=True)
    files = sorted((p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in MEDIA), key=lambda p: str(p).casefold())
    excluded=[]
    if not allow_repeats:
        from .history import unseen_files
        files,excluded=unseen_files(files,history)
    if not 1 <= count <= len(files):
        raise ValueError(f"Requested {count} tracks from {len(files)} available unseen files; excluded {len(excluded)} previously used files")
    chosen = random.Random(seed).sample(files, count)
    return {"source": str(source), "seed": seed, "tracks": [{"id": f"track_{i:02}", "path": str(p)} for i, p in enumerate(chosen, 1)],
            'history_policy':'explicit repeat allowance' if allow_repeats else 'exclude completed-set sources',
            'excluded_previous_sources':excluded}
