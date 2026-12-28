"""Cross-check a bass attack during the tail of a preceding stroke.

These are measurements on the original PCM and a simultaneous drum
estimate. A predicted beat, an interpolated onset, or a missing neighbour
cannot create an event.
"""
import numpy as np

from .pulse_foreground import _correlation, _fit, _tonal
from .pulse_masked import _confirm, _layer
from .pulse_ramp import _backtrack


def _low_body(y, frame, rate):
    # A sustained low note needs a separate onset, not a continuation of
    # the preceding note. Inspect the same frequency span before and after.
    w = round(.010*rate)
    before = y[frame-w:frame].astype(float)
    after = y[frame:frame+w].astype(float)
    spectra = []
    for v in (before, after):
        sp = np.square(np.abs(np.fft.rfft(v, n=rate//10, axis=0))).sum(axis=1)
        spectra.append(sp)
    old, fresh = spectra
    return (np.mean(after**2) > 1.e-5 and
            fresh[2:32].sum() > max(.80*fresh.sum(), 15*old[:32].sum()))


def _step_candidate(signal, lo, hi, rate):
    # A quiet low stroke does not have to dominate broadband power if a
    # loud upper partial continues. A discontinuity can still be located
    # by its third difference. This only nominates a sample.
    d = np.diff(signal[lo-3:hi].astype(float), n=3, axis=0)
    p = np.square(d).mean(axis=1)
    i = int(p.argmax())
    pad = round(.003*rate)
    if i < pad or i+pad >= len(p):
        return None
    if p[i] < max(.0001, 64*np.mean(p[i-pad:i-2])):
        return None
    if np.max(p[:i-2]) > .5*p[i] or np.max(p[i+3:]) > .5*p[i]:
        return None
    return lo+i-1


def bass_step(x, y, lo, hi, rate):
    """A sharp low attack under a still ringing cymbal."""
    mark = _step_candidate(y, lo, hi, rate)
    if (mark is None or _step_candidate(x, lo, hi, rate) != mark
            or not _low_body(y, mark, rate)):
        return None
    views = [_tonal(x, y, mark, rate, upper=v) for v in (False, True)]
    if any(not result or result[0] != mark or result[1]["stereo_correlation"] < .98
           or any(u != mark for u in result[1]["crossings"]) for result in views):
        return None
    delta = [s[mark].astype(float)-s[mark-1] for s in (x, y)]
    if _correlation(*delta) < .97:
        return None
    evidence = _confirm(x, y, mark, rate)
    if len(evidence) < 2:
        return None
    return mark, dict(bass_step=True, support=evidence,
                      crossings=[[int(t-mark) for t in hit[1]["crossings"]] for hit in views])


def _centres(x, y, at, rate):
    # In a decaying noise bed, a single high threshold can cross several
    # hundred microseconds late. Require agreement across prediction
    # histories in each channel pair *and* in the raw layer.
    raw = [_layer(y, at, rate, w) for w in (.004, .006, .008, .010, .012)]
    if None in raw:
        return None
    starts = [raw, [], []]
    body = y[at:at+round(.016*rate)]
    for span in (.008, .012, .016, .020, .024):
        view = _fit(x, y, at, rate, span)
        if not view or view[1] < .98:
            return None
        first = min(view[0])
        for values, residual in zip(starts[1:], view[2]):
            onset = _backtrack((residual,), first, rate, body=body)
            values.append(int(at-round(.004*rate)+onset))
    # Minimise the largest distance to a majority in each of the three
    # independent estimates. Do not pool votes from two signals against
    # a third. Every history group must support the same sample.
    centres = np.median(starts, axis=1).astype(int)
    candidates = np.arange(centres.min(), centres.max()+1)
    errors = np.abs(np.asarray(starts)[None, :, :] - candidates[:, None, None])
    worst = np.partition(errors, 2, axis=2)[:, :, 2].max(axis=1)
    valid = worst*1.e6 <= 100*rate
    if not valid.any():
        return None
    cost = errors.sum(axis=(1, 2))
    frame = int(candidates[valid][np.argmin(cost[valid])])
    return frame, [[int(t-frame) for t in seq] for seq in starts]


def bass_envelope(x, y, at, rate, prior):
    """Refine only an existing edge on a slowly rising low stroke."""
    if abs(at-prior) > .0015*rate or not _low_body(y, at, rate):
        return None
    obs = _centres(x, y, at, rate)
    if not obs:
        return None
    frame, estimates = obs
    if not .00012*rate < abs(frame-prior) <= .001*rate:
        return None
    proof = _confirm(x, y, frame, rate)
    if len(proof) < 2 or min(v["min_correlation"] for v in proof.values()) < .90:
        return None
    return frame, dict(bass_envelope=estimates, support=proof)
