"""Birth-first proof when a recycled PID denies SYNCHRONIZE access."""
import ctypes
from ctypes import wintypes
from process_watch import BirthFirstWindows as OriginalBirthFirstWindows
class BirthFirstWindows(OriginalBirthFirstWindows):
 def finished(self,identity):
  try:return super().finished(identity)
  except RuntimeError as original:
   # Limited query may be permitted even when waiting on a system service is not.
   # A different OS creation time proves only the OLD named process has ended.
   handle=self.kernel.OpenProcess(0x1000,False,identity['pid'])
   if not handle:
    # psutil uses the OS process table when a protected process denies a handle.
    # The broad margin avoids treating float conversion as a different birth.
    import psutil
    try:birth_epoch=psutil.Process(identity['pid']).create_time()
    except psutil.NoSuchProcess:return True
    except psutil.Error:raise original
    expected=(identity['birth_ticks']-116444736000000000)/10000000
    if abs(birth_epoch-expected)>.01:return True
    raise original
   try:
    times=[wintypes.FILETIME()for _ in range(4)]
    if self.kernel.GetProcessTimes(handle,*[ctypes.byref(t)for t in times]):
     birth=(times[0].dwHighDateTime<<32)|times[0].dwLowDateTime
     if birth!=identity['birth_ticks']:return True
    raise original
   finally:self.kernel.CloseHandle(handle)
