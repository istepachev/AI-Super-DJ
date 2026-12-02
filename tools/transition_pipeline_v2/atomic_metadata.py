"""Retry only an atomic metadata rename briefly blocked by a Windows reader."""
from pathlib import Path
import time

def replace(source,target,*,attempts=50,delay=.05):
 source,target=Path(source),Path(target)
 if source.parent.resolve()!=target.parent.resolve()or source.suffix!='.new'or target.suffix!='.json':raise ValueError('Expected same-directory staged JSON metadata')
 for attempt in range(attempts):
  try:source.replace(target);return
  except PermissionError as error:
   if getattr(error,'winerror',None)not in(5,32,33)or attempt==attempts-1:raise
   time.sleep(delay)
