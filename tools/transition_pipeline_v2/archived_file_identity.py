"""Preserve the original content key of a byte-exact archived logical file.
Original lease, registry, admission and audio-quality calls stay unchanged.
"""
from pathlib import Path
from contextlib import contextmanager
import json,hashlib,types
_legacy_identity=None

@contextmanager
def installed():
 import superdj.execution as execution
 import result_archive as archive
 original=execution.identity
 global _legacy_identity
 legacy_globals=dict(original.__globals__);legacy=types.FunctionType(original.__code__,legacy_globals,original.__name__,original.__defaults__,original.__closure__);legacy_globals['identity']=legacy;_legacy_identity=legacy
 def identity(value):
  if isinstance(value,(str,Path)):
   try:
    path=Path(value)
    eligible=path.is_absolute()and path.is_relative_to(archive.V/'working')and not path.is_file()
   except(ValueError,OSError):return original(value)
   if eligible:
    row=archive.rd().get(str(path))
    if row is not None:
     if row.get('verified_full_original_bytes')is not True:raise RuntimeError('Unverified logical file identity')
     if row.get('codec')not in(None,'wavpack_exact_wave_v1','wave_exact_delta_v1','exact_block_copy_v1'):raise RuntimeError('Unsupported logical file archive')
     file=archive.safe(row['archive']);session=execution.current();actual=session.digest(file)if session is not None else execution.sha256(file)
     if actual!=row['archive_sha256']:raise RuntimeError('Logical file archive changed')
     if row.get('codec')=='exact_block_copy_v1':
      # Verify its complete base, raw or independently verified archived.
      __import__('exact_block_bytes').checked(row,session)
     elif row.get('codec')=='wave_exact_delta_v1':
      base=archive.safe(row['base_logical']);assert base.is_file();base_hash=session.digest(base)if session is not None else execution.sha256(base)
      if base_hash!=row['base_sha256']:raise RuntimeError('Logical delta base changed')
     if type(row['bytes'])is not int or row['bytes']<=0 or len(row['sha256'])!=64:raise RuntimeError('Invalid original byte witness')
     return dict(sha256=row['sha256'],bytes=row['bytes'])
  return original(value)
 execution.identity=identity
 try:yield
 finally:
  if execution.identity is not identity:raise RuntimeError('Logical file identity scope changed unexpectedly')
  execution.identity=original
  _legacy_identity=None

def legacy_terminal_key(*args,**kwargs):
 # Only reproduce the former exact serialization for a semantic equality
 # comparison. Never grant execution or replace a mandatory guard.
 if _legacy_identity is None:return None
 import source_context
 def key(value):return hashlib.sha256(json.dumps(_legacy_identity(value),sort_keys=True,allow_nan=False).encode()).hexdigest()
 fn=source_context.terminal_key;copied=types.FunctionType(fn.__code__,dict(fn.__globals__,key_for=key),fn.__name__,fn.__defaults__,fn.__closure__)
 return copied(*args,**kwargs)
