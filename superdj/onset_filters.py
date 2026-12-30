"""Short-lived filter work shared by probes of one stereo event.

The initial conditions depend only on the filter coefficients. Each actual
pass still uses its own signal, boundary values and forward/backward filters.
There is no disk state or reuse by time alone.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.signal import sosfilt, sosfilt_zi, sosfiltfilt


@lru_cache(maxsize=48)
def _initial(coefficients):
    sos = np.frombuffer(coefficients, dtype=np.float64).reshape(-1, 6).copy()
    # Default odd extension spans three times the effective tap count.
    at_origin = min(np.count_nonzero(sos[:, k] == 0.) for k in (2, 5))
    width = 3*(2*len(sos)+1-at_origin)
    state = sosfilt_zi(sos)[:, :, None]
    state.flags.writeable = False
    return width, state


def filter_stereo(sos, signal):
    if (sos.dtype != np.float64 or signal.dtype != np.float64 or
            signal.ndim != 2 or signal.shape[1] != 2 or sos.ndim != 2 or sos.shape[1] != 6):
        return sosfiltfilt(sos, signal, axis=0)
    width, initial = _initial(sos.tobytes())
    if len(signal) <= width:
        return sosfiltfilt(sos, signal, axis=0)
    pad = np.empty((len(signal)+2*width, 2), dtype=signal.dtype)
    pad[width:-width] = signal
    pad[:width] = 2*signal[0]-signal[width:0:-1]
    pad[-width:] = 2*signal[-1]-signal[-2:-width-2:-1]
    first, _ = sosfilt(sos, pad, axis=0, zi=initial*pad[0])
    back, _ = sosfilt(sos, first[::-1], axis=0, zi=initial*first[-1])
    return back[width:-width][::-1]
