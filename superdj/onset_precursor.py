"""Identify the sharp jump into an isolated burst over a rising noise bed.

An early low-level precursor makes the long variance model ambiguous.
Require a second, strongly discontinuous change against its *local*
background, followed by sustained broadband energy. These listening
proposals never participate in a drum vote.
"""
from __future__ import annotations

import numpy as np


def _local_edge(source, centre, rate, order, prior):
    n, search, margin, tail, back = (round(t*rate) for t in (.010, .0015, .0017, .006, .008))
    x = np.diff(source[centre-n-order:centre+n].astype(float), n=order, axis=0)
    a, b = x[n-back:n-margin], x[n+margin:n+tail]
    base, vectors = np.linalg.eigh(a.T@a/len(a))
    transform = vectors/np.sqrt(np.maximum(base, max(base[-1]*3e-5, 1.e-14)))
    u = b@transform
    future, rotation = np.linalg.eigh(u.T@u/len(u))
    ratio = float(future[-1]/max(.1, future[0]))
    if future[-1] < 100 or ratio < 40:
        return
    direction = transform@rotation[:, -1]
    signal = x@direction
    post = signal[n+margin:n+tail]
    power = abs(np.fft.rfft(post*np.hanning(len(post))))**2
    participation = float(power.sum()**2/max(1.e-40, power@power))
    if participation < 5 or np.mean((post/np.linalg.norm(direction))**2) < 1.e-10:
        return
    energy = signal**2
    i = np.arange(n-search, n+search+1)
    cs = np.r_[0., energy.cumsum()]
    windows = []
    for before, after in ((.00025, .00042), (.0005, .00075), (.00075, .001)):
        l, r = round(before*rate), round(after*rate)
        left = np.maximum(1.e-12, (cs[i]-cs[i-l])/l)
        right = np.maximum(1.e-12, (cs[i+r]-cs[i])/r)
        peak = np.lib.stride_tricks.sliding_window_view(energy, l)[i-l].max(axis=1)
        jump = energy[i]/np.maximum(left, max(future[-1]*.0008, 1.))
        ok = (right >= 25*left) & (right >= .04*future[-1]) & (energy[i] >= 4*peak)
        candidates = np.flatnonzero(ok & (jump >= 36))
        if not len(candidates) or (candidates[-1]-candidates[0])*8000 > rate:
            return
        k = int(candidates[jump[candidates].argmax()])
        if not k or k == len(i)-1:
            return
        windows.append(dict(frame=centre+int(i[k])-n, jump=float(jump[k]),
                            growth=float(right[k]/left[k]), lengths=[l, r]))
    # A true first attack followed by a louder click must retain its time.
    # Require sound before the old marker and no step up at that marker.
    lo = prior-centre+n
    hi = min(w["frame"] for w in windows)-centre+n
    if hi <= lo+round(.0002*rate):
        return
    bed = float(energy[lo-round(.0005*rate):lo].mean())
    between = float(energy[lo:hi-1].mean())
    # Account for the ramp already in progress. Compare the segment
    # after the old marker with the louder half of the same pre-roll.
    mid = lo-round(.00025*rate)
    early = float(energy[lo-round(.0005*rate):mid].mean())
    late = float(energy[mid:lo].mean())
    # Predict the intervening energy by linear continuation in power.
    # This forecast uses only the two non-overlapping pre-marker halves.
    growth = late-early
    floor = late+growth*(.5+(hi-lo-1)/(2*(lo-mid)))
    # A short click at the earlier time can disappear in a mean.
    # Reject any sharp spike in the intervening first differences.
    crest = float(energy[lo:hi-2].max()/max(late, 1.e-12))
    if order == 1 and crest > 5.:
        return
    # A click followed by falling energy is not a continuous rise.
    # Require sustained energy on both sides of the bridge midpoint
    # and a louder bed after the candidate, well clear of its own peak.
    split = (lo+hi)//2
    bridge = [float(energy[lo:split].mean()), float(energy[split:hi-3].mean())]
    if min(bridge) < late or future[-1] < 10*max(bridge) or max(bridge) > 2*min(bridge):
        return
    if bed < 4. or early < 2. or late < 2.*early or between > 4.*floor:
        return
    return dict(order=order, bridge=bridge, crest=crest, bed=bed, between=between, early=early, late=late, forecast=floor,
                windows=windows, contrast=ratio, bands=participation,
                strength=float(future[-1]))


def burst_jump(source, guide, width, prior, rate):
    """Test three derivative orders and two shifted estimates of the background."""
    if (prior is None or not isinstance(source, np.ndarray) or source.ndim != 2 or
            source.shape[1] != 2 or not 32000 <= rate <= 96000 or
            min(prior, len(source)-prior) < round(.013*rate) or
            2*abs(prior-guide) >= width):
        return
    radius = round(.012*rate)
    window = source[prior-radius:prior+radius]
    if not np.isfinite(window).all() or np.max(np.abs(window)) >= 1.:
        return
    probes, trials = [], []
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            for shift in (0, -round(.00025*rate), round(.00025*rate)):
                for order in (1, 3, 5):
                    probe = _local_edge(source, prior+shift, rate, order, prior)
                    if probe is None:
                        return
                    probes.append(dict(probe, shift=shift))
                    trials.extend(w["frame"] for w in probe["windows"])
                    if ((max(trials)-min(trials))*8000 > rate
                            or (min(trials)-prior)*4000 <= rate
                            or max(trials)-prior >= rate*.0012
                            or any(2*abs(t-guide) >= width for t in trials)):
                        return
    except (FloatingPointError, np.linalg.LinAlgError):
        return
    return dict(method="burst_jump", frame=sorted(trials)[len(trials)//2],
                trials=trials, views=probes, advisory_only=True)
