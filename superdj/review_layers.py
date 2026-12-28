"""Additional evidence for *selected* review cells containing overlapping attacks."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

from .sample_locked_deck import lock_attack_samples, locate_preserved_attack
from .source_deck_fronts import _change, _match


def _rises(signal, rate, reach):
    """Find separate rises at several scales, without a strongest-hit veto."""
    cs = np.r_[0., np.cumsum(np.mean(signal**2, axis=1))]
    mid = len(signal)//2
    pos = np.arange(mid-reach, mid+reach+1)
    votes = []
    for scale in (.00095, .00161, .00227):
        h = round(rate*scale)
        ahead = (cs[pos+h] - cs[pos])/h
        prior = (cs[pos] - cs[pos-2*h])/(2*h)
        ratio = (ahead+1e-8)/(prior+.008*ahead+1e-8)
        for i in find_peaks(ratio, height=3.15, distance=round(h*1.6))[0]:
            if ahead[i] < 1e-8:
                continue
            level = (ahead[i]-prior[i])/np.log((ahead[i]+1e-12)/(prior[i]+1e-12))
            span = np.arange(pos[i]-h//2, pos[i]+h//2+1)
            at = int(span[np.argmin(cs[span]-level*span)])-mid
            if abs(at) < reach:
                votes.append((at, h, ratio[i], ahead[i]))
    tolerance = round(.00058*rate)
    result = []
    for at, _, _, _ in votes:
        group = [v for v in votes if abs(v[0]-at) <= tolerance]
        if len(set(v[1] for v in group)) < 2:
            continue
        point = int(round(np.median([v[0] for v in group])))
        if not any(abs(point-v[0]) <= tolerance for v in result):
            result.append((point, float(np.median([v[2] for v in group])),
                           float(np.median([v[3] for v in group]))))
    return sorted(result)


def review_layers(source, deck, source_centre, target, rate):
    """Return all corroborated stereo rises. This diagnostic never authorizes a move.

    An on-grid kick, a bright clap and a later hat can occupy one control.
    Search independently in both streams, then require a unique match at
    three durations. Repeated tones and broad swells can remain unresolved.
    """
    radius, reach = round(.05*rate), round(.027*rate)
    patches = []
    for audio, centre in ((source, source_centre), (deck, target)):
        if (rate < 16000 or audio.ndim != 2 or audio.shape[1] != 2
                or not isinstance(centre, (int, np.integer))
                or not radius <= centre <= len(audio)-radius):
            raise ValueError("Invalid stereo review window")
        patch = _change(audio[centre-radius:centre+radius])
        if not np.isfinite(patch).all():
            raise ValueError("Non-finite review window")
        patches.append(patch)
    native, rendered = patches
    original = _rises(native, rate, reach)
    pre, sep = round(.00068*rate), round(.00045*rate)
    rows = []
    rises = _rises(rendered, rate, reach)
    for i, (offset, ratio, power) in enumerate(rises):
        positions, scores = [], []
        # A louder neighbour can take over a long correlation window.
        # End the three probes before that attack, even if its lag differs.
        reach_end = round(.010*rate)
        if i+1 < len(rises):
            reach_end = min(reach_end, rises[i+1][0]-offset-round(.0004*rate))
        if reach_end < round(.003*rate):
            continue
        for width in (min(round(.00227*rate), reach_end//3), reach_end//2, reach_end):
            at = radius+offset
            pos, score, other = _match(native[radius-reach-pre:radius+reach+width],
                                       rendered[at-pre:at+width], sep)
            if pos in (0, 2*reach) or score < .65 or score < other+.08:
                break
            positions.append(pos-reach)
            scores.append(score)
        if len(positions) != 3 or max(positions)-min(positions) > max(2, round(.00005*rate)):
            continue
        location = int(np.median(positions))
        if not any(abs(t-location) <= round(.0013*rate) for t, _, _ in original):
            continue
        rows.append(dict(target=int(target), offset=offset, native_offset=location,
                         source_front=int(source_centre)+location, correlation=min(scores),
                         rise_db=float(10*np.log10(ratio)), power_db=float(10*np.log10(power))))
    return rows


def lock_review_cell(audio, rate, observed, target, left, right):
    """Relocate one confirmed stereo hit, spanning its old position as well.

    On the return side a short crossfade can land *before* the original
    attack, leaving a second copy of its beginning. Reserve a long enough
    translation plateau on that side and verify it on the resulting PCM.
    """
    if (rate < 16000 or audio.ndim != 2 or audio.shape[1] != 2
            or not all(isinstance(t, (int, np.integer)) for t in (left, observed, target, right))
            or not 0 <= left < min(observed, target) < max(observed, target) < right <= len(audio)):
        raise ValueError("Invalid isolated stereo review cell")
    offset = int(observed-target)
    if abs(offset) > round(.025*rate):
        raise ValueError("Excessive review displacement")
    guard = round(.009*rate)
    half = round(.055*rate)
    # The transport protects half the shorter gap minus one half-join.
    long_side = max(half, 3*abs(offset) + 2*(guard + round(.006*rate)) + 4)
    start = int(target)-(long_side if offset < 0 else half)
    end = int(target)+(long_side if offset > 0 else half)
    if start < left or end > right:
        raise ValueError("Insufficient independent space for a return crossfade")
    k = int(target)-start
    result, joins = lock_attack_samples(audio[start:end], rate, [(k+offset, k)],
                                        maximum_shift_seconds=.025)
    lo, hi = k+min(offset, 0)-guard, k+max(offset, 0)+guard
    if (not np.array_equal(result[lo:hi], audio[start+lo+offset:start+hi+offset])
            or locate_preserved_attack(result, audio[observed-guard:observed+guard],
                                       k, abs(offset)+guard) != k):
        raise ValueError("Missing or repeated stereo onset in the review cell")
    return start, result, joins


def shift_review_band(audio, rate, observed, target, *, low, high=None, end_before=None):
    """Translate a reviewed band in a tapered local window, leaving its complement fixed.

    Use only after independent evidence for a distinct layer. For an early
    clap set end_before to the kick frame so no kick samples are extracted.
    Return the actual extracted stereo component for a separate null test.
    """
    delay = target-observed
    if (rate < 16000 or audio.ndim != 2 or audio.shape[1] != 2
            or audio.dtype.kind != 'f' or not np.isfinite(audio).all()
            or not all(isinstance(t, (int, np.integer)) for t in (observed, target))
            or not 0 < abs(delay) <= round(.025*rate)
            or not 0 < low < rate/2 or high is not None and not low < high < rate/2):
        raise ValueError("Invalid isolated review move")
    pad = round(.095*rate)
    begin, stop = min(observed, target)-pad, max(observed, target)+pad
    if begin < 0 or stop > len(audio):
        raise ValueError("Truncated layer context")
    if high is not None and end_before is not None:
        raise ValueError("A narrow band needs time for an independent release")
    taper = round((.00884 if high is not None else .0013)*rate)
    start = observed-taper-round((.00159 if high is not None else .00028)*rate)
    end = observed+round(.038*rate)
    release = round(.015*rate)
    if end_before is not None:
        if (not isinstance(end_before, (int, np.integer))
                or not observed+round(.003*rate) < end_before <= target):
            raise ValueError("No independent space before protected attack")
        end = end_before
        release = round(.00065*rate)
    if max(end, end+delay) > stop or min(start, start+delay) < begin:
        raise ValueError("Invalid component support")
    filt = butter(6, (low, high) if high else low, fs=rate, output='sos',
                  btype='bandpass' if high else 'highpass')
    local = audio[begin:stop].astype(np.float64)
    band = sosfiltfilt(filt, local, axis=0)
    component = band[start-begin:end-begin].copy()
    component[:taper] *= np.sin(np.linspace(0, np.pi/2, taper))[:, None]**2
    component[-release:] *= np.cos(np.linspace(0, np.pi/2, release))[:, None]**2
    if high is not None:
        # A windowed low-mid tone can leak into the bass. Remove that
        # leakage on both sides of the window before translating it.
        padded = np.zeros_like(local)
        padded[start-begin:end-begin] = component
        guard = butter(5, low*.9, btype='highpass', fs=rate, output='sos')
        band = sosfiltfilt(guard, padded, axis=0)
        margin = round(.034*rate)
        start, end = start-margin, end+margin
        if min(start, start+delay) < begin or max(end, end+delay) > stop:
            raise ValueError("Insufficient midrange context")
        component = band[start-begin:end-begin].copy()
        component[:taper] *= np.sin(np.linspace(0, np.pi/2, taper))[:, None]**2
        component[-taper:] *= np.cos(np.linspace(0, np.pi/2, taper))[:, None]**2
    if np.max(np.abs(component)) < 1.e-7:
        raise ValueError("No measurable layer")
    local[start-begin:end-begin] -= component
    local[start+delay-begin:end+delay-begin] += component
    out = audio.copy()
    out[begin:stop] = local
    if not np.isfinite(out).all() or np.max(np.abs(out)) >= 1.:
        raise ValueError("Unsafe isolated layer output")
    return out, int(start), component
