"""Locate distinct neighbouring rises without moving the verified main pulse.

A second rise can be a component of the same drum or another instrument.
The public function returns measurements only, never additional grid anchors.
"""
import numpy as np
from .review_witness import support
from .review_percussion import _ranked_peaks


def _fast_edges(x, rate):
    """Locate a rise in trailing differences. No look-ahead filtering.

    Long windows can mask the second of two tightly spaced hits. Compute
    both short-window contrasts before testing independent spectral support.
    """
    ms = rate / 1000
    delta = np.diff(x.astype(float), axis=0, prepend=x[:1])
    signals = {"L": delta[:, 0], "R": delta[:, 1],
               "mid": delta.mean(axis=1), "side": (delta[:, 1]-delta[:, 0])*.5}
    center = len(x)//2
    idx = center + np.arange(-round(16*ms),round(16*ms)+1)
    results = []
    for name, signal in signals.items():
        cs = np.r_[0.,np.cumsum(signal**2)]
        gains = []
        for scale in (.8,1.6):
            w = round(scale*ms)
            head = (cs[idx+w]-cs[idx])/w
            base = (cs[idx]-cs[idx-w])/w
            # Require a non-stationary burst with energy
            # on several samples, before looking at inter-channel consensus.
            eps = max(np.max(head)*1.e-4,1.e-10)
            score = np.where(head > 1.e-6, (head+eps)/(base+eps), 0.)
            gains.append(score)
        scores = np.minimum(*gains)
        for p in _ranked_peaks(scores, round(2.5*ms)):
            if scores[p] < 7.:
                break
            k = idx[p]
            w = round(ms)
            high = (cs[k+w]-cs[k])/w + 1.e-11
            low = (cs[k]-cs[k-w])/w + 1.e-11
            if high < 5*low:
                continue
            threshold = (high-low)/np.log(high/low)
            span = np.arange(k-w//2,k+w//2+1)
            origin = span[np.argmin(cs[span]-span*threshold)]
            energy = signal[origin:origin+w]**2
            # One discontinuity in the PCM causes two large differences.
            # The rest of the window must still contain a burst.
            remain = np.partition(energy, -2)[:-2].sum()
            if (remain < max(2*low*w,.15*energy.sum()) or
                    np.count_nonzero(energy > .04*high) < max(3,round(.15*w))):
                continue
            results.append(dict(view=name, offset=int(origin-center),
                                strength=float(10*np.log10(scores[p]))))
    return sorted(results,key=lambda e:-e["strength"])


def nearby_fronts(source, drums, frame, rate, *, drum_start=0):
    """Inspect a verified arrival, with frame measured in source samples."""
    if (not isinstance(rate, (int, np.integer)) or not 16000 <= rate <= 192000
            or not isinstance(frame, (int, np.integer)) or not 0 <= frame < len(source)
            or not isinstance(drum_start, (int, np.integer)) or drum_start < 0
            or drum_start + len(drums) > len(source)
            or any(x.ndim != 2 or x.shape[1] != 2 or x.dtype.kind != "f" for x in (source, drums))):
        raise ValueError("Invalid source, drum estimate or sample position")
    seconds = rate / 1000
    middle = round(90 * seconds)
    local = frame - drum_start
    if local < middle or local + middle > len(drums):
        return []
    a = source[frame-middle:frame+middle]
    b = drums[local-middle:local+middle]
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Non-finite waveform")
    signals = []
    for x in (a, b):
        signals.append(_fast_edges(x,rate))
    rows = []
    width = round(.050 * rate)
    for edge in signals[0]:
        offset = edge["offset"]
        if not 3.5 * seconds <= abs(offset) <= 15 * seconds:
            continue
        if any(abs(row["offset"] - offset) < 2 * seconds for row in rows):
            continue
        # Require agreement across the full stereo source and its drum estimate.
        # Ignore lone channels with no corroborating view.
        groups = [[e for e in view if abs(e["offset"] - offset) <= .35 * seconds]
                  for view in signals]
        if not all(len({e["view"] for e in group}) >= 2 for group in groups):
            continue
        k = middle + offset
        bands = support(a[k-width:k+width], b[k-width:k+width], rate)
        if len(bands) < 2:
            continue
        # Local energy of the earlier rise must increase before the later
        # event can contribute to the measurement.
        space = min(round(2.5 * seconds), abs(offset) - round(.7 * seconds))
        onset = np.diff(b[k:k+space].astype(float), axis=0)
        prior = np.diff(b[k-space:k].astype(float), axis=0)
        ratio = float(10*np.log10((np.mean(onset**2)+1e-12)/(np.mean(prior**2)+1e-12)))
        if ratio < 4.5:
            continue
        rows.append(dict(offset=int(offset), frame=int(frame+offset), rise_db=ratio,
                         source_views=len({e["view"] for e in groups[0]}),
                         drum_views=len({e["view"] for e in groups[1]}), bands=bands))
    return sorted(rows, key=lambda r: r["offset"])
