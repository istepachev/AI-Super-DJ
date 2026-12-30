"""Check that a measured attack belongs to one continuous piece of audio.

A copied centre can be a perfect match to an instrument in another bar.
Check both channels *outside* its core too. This veto can withhold an
acoustic reference for review. It can never locate or certify a drum.
"""
from functools import lru_cache

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import firwin, lfilter


@lru_cache(maxsize=1)
def _kernel():
    # Normalized to Nyquist. A discontinuity has out-of-band energy even
    # when the reliable musical bandwidth of the recording is much lower.
    return firwin(49, .92, pass_zero=False)


def _dropout(x, rate):
    """Report a bounded digital gap, never a fade to real silence."""
    silent = np.all(x == 0., axis=1)
    if not silent.any():
        return False
    edges = np.diff(np.r_[False, silent, False].astype(np.int8))
    margin = max(3, round(.001*rate))
    for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if (a < margin or b+margin > len(x)
                or not .0004*rate <= b-a <= .008*rate):
            continue
        left, right = x[a-margin:a], x[b:b+margin]
        if all(np.max(abs(wave[edge])) > max(1.e-5, .15*np.max(abs(wave)))
               for wave, edge in ((left, -1), (right, 0))):
            return True
    return False


def discontinuity(source, frame, rate):
    """Check for a dropout or isolated spectral breaks around one arrival.

    Return None on a clean window. An incomplete recording is not positive
    evidence. The test receives no guide, edit type, donor or expected time.
    """
    half = round(.030*rate)
    if frame < half or frame+half > len(source):
        return "insufficient_margin"
    x = source[frame-half:frame+half].astype(float)
    band = round(.025*rate)
    if _dropout(x[half-band:half+band], rate):
        return "digital_gap"
    # Compare each sample with flanking RMS levels, leaving a gap for the
    # FIR response. At low rates the half-kernel sets the minimum spacing.
    kernel = _kernel()
    delay = len(kernel)//2
    delta = lfilter(kernel, [1.], x, axis=0)[delay:]
    power = np.einsum("ij,ij->i", delta, delta)
    radius = max(1, round(.001*rate))
    flank = radius+max(delay+1, round(.00045*rate))
    local = uniform_filter1d(power, 2*radius+1)
    band = min(band, half-flank-radius-2*delay)
    indices = np.arange(half-band, half+band)
    floor = np.maximum(0., .5*(local[indices-flank]+local[indices+flank]))
    ratio = power[indices]/(1.e-14+floor)
    i = int(np.argmax(ratio))
    if ratio[i] >= 128**2:
        return "abrupt_break"
    if ratio[i] >= 24**2:
        # A normal attack can produce one peak. Two discontinuities
        # straddling a candidate can indicate a separately edited core.
        opposite = indices <= min(half, indices[i]-radius) if i >= band else (
            indices >= max(half, indices[i]+radius))
        if np.any(ratio[opposite] >= 12**2):
            return "isolated_centre"
    return None
