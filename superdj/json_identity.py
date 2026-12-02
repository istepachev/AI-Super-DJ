"""Content identity for JSON-only control data, using the standard library.

The serialized key matches execution.key_for on readable JSON data and file
references. Scientific-array objects belong to that general API instead. This
module deliberately never imports NumPy, SciPy or any sound processor.
"""
import errno
import hashlib
import json
from pathlib import Path


def _identity(value,seen):
    if isinstance(value,dict):
        if any(type(key)is not str for key in value):raise TypeError('Control JSON keys must be strings')
        return {key:_identity(item,seen) for key,item in value.items()}
    if isinstance(value,(list,tuple)):return [_identity(item,seen) for item in value]
    if isinstance(value,(str,Path)):
        token=str(value)
        if token in seen:return seen[token]
        try:
            path=Path(value);is_file=path.is_file()
        except ValueError:
            seen[token]=token;return token
        except OSError as error:
            # Ordinary prose can be an invalid filesystem name. A permission or
            # I/O error on a real reference must not become a different identity.
            if error.errno in (errno.ENOENT,errno.ENOTDIR,errno.EINVAL,errno.ENAMETOOLONG):
                seen[token]=token;return token
            raise
        if is_file:
            with path.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
            result={'sha256':digest,'bytes':path.stat().st_size}
        else:result=token
        # This memo exists for one identity operation only. Repeated role/method
        # labels must not trigger thousands of redundant filesystem probes.
        seen[token]=result;return result
    if value is None or type(value)in(int,float,bool):return value
    raise TypeError('JSON-only control identity does not accept scientific-array or custom objects')


def identity(value):
    return _identity(value,{})


def key_for(value):
    return hashlib.sha256(json.dumps(identity(value),sort_keys=True,allow_nan=False).encode()).hexdigest()
