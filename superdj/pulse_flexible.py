"""Held-out search for naturally moving quarter pulses.

This module only relocates **search intervals** in source audio. It never
writes a timing map, a cue, an observed event or a production lock.
"""
import numpy as np


def _path(curve, clock, rate, hop, train):
    """Search a smooth local offset with bounded rate and acceleration."""
    n = len(clock)-1
    spacing = np.diff(clock).astype(float)
    period = np.median(spacing)
    step = max(1, round(.002*rate/hop))
    bound = min(160, int(.34*min(spacing)/(hop*step)))
    axis = np.arange(-bound, bound+1)*step
    maximum = max(1, min(11, int(.042*period/(hop*step))))
    slopes = np.arange(-maximum, maximum+1)
    # Pulse identities must not exchange even on swung live material.
    positions = clock[:, None]+hop*axis
    bins = np.rint(positions/hop).astype(int)
    valid = (bins >= 0) & (bins < len(curve))
    valid[-1] = positions[-1]-.25*spacing[-1] < (len(curve)-1)*hop
    # Do not use sound from held-out quarters in the training objective.
    weights = curve[np.clip(bins,0,len(curve)-1)]
    scale = max(.15, np.median(weights[:-1][train].max(axis=1)))
    reward = np.clip(weights/scale, 0., 1.7)
    reward[~np.r_[train, False]] = 0.
    reward -= .08*(axis*hop/period)**2
    reward[~valid] = -np.inf
    # Preference for constant rate, without forcing it.
    velocity = slopes*step*hop/period
    slope_penalty = .06*(velocity/.015)**2
    accel = .42*((velocity[:, None]-velocity[None, :])/.008)**2
    value = reward[0, :, None]-slope_penalty
    paths = []
    prev = np.arange(len(axis))[:, None]-slopes
    legal = (prev>=0)&(prev<len(axis))
    clipped = np.clip(prev,0,len(axis)-1)
    for t in range(1,n+1):
        choices = value[:, :, None]-accel
        best = choices.argmax(axis=1)
        entries = np.take_along_axis(choices,best[:,None, :],axis=1)[:, 0, :]
        value = entries[clipped,np.arange(len(slopes))]+reward[t, :, None]-slope_penalty
        value[~legal] = -np.inf
        paths.append(best.astype('uint8'))
    if not np.isfinite(value).any():
        return None
    pos, slope = np.unravel_index(value.argmax(),value.shape)
    times = np.empty(n+1,dtype=np.int64)
    for t in range(n,0,-1):
        times[t] = positions[t,pos]
        pos -= int(slopes[slope])
        slope = int(paths[t-1][pos,slope])
    times[0] = positions[0,pos]
    return times


def _crosscheck(curve, q, rate, hop, meter):
    n = len(q)-1
    i = np.arange(n)
    # Mask one quarter per bar. Rotate the omitted beat through all roles.
    which = (i+i//meter)%meter
    full = _path(curve,q,rate,hop,np.ones(n,dtype=bool))
    if full is None:
        return None
    leave = np.empty_like(q[:-1])
    for j in range(meter):
        test = which==j
        part = _path(curve,q,rate,hop,~test)
        if part is None:
            return None
        leave[test] = part[:-1][test]
    return full, leave


def _flexible_clock(mix, layer, quarters, rate, hop, role, meter):
    """Only propose a clock that generalises to every withheld quarter.

    A regular search is preferred. This second and final search tests the
    changing tempo case, keeping both source and percussion evidence. The
    complete pass needs to agree with the independent prediction for each
    position, even at the start and end of a transition.
    """
    q = np.asarray(quarters, dtype=np.int64)
    n = len(q)-1
    if n < 4*meter or n > 256 or np.min(np.diff(q)) < .24*rate:
        return None
    result = _crosscheck(np.sqrt(mix*layer), q, rate, hop, meter)
    if result is None:
        return None
    full, leave = result
    separation = int(np.max(np.abs(full[:-1]-leave)))
    if (separation > .018*rate or np.max(np.abs(full-q)) < .015*rate
            or np.min(np.diff(full)) < .24*rate or full[0] < 0
            or full[-1]-.25*(full[-1]-full[-2]) >= (len(mix)-1)*hop):
        return None
    def sample(curve, frames):
        return curve[np.rint(frames/hop).astype(np.int64)]
    validation = []
    for view, curve in (('source', mix), ('layer', layer)):
        old = sample(curve, q[:-1])
        held = sample(curve, leave)
        complete = sample(curve, full[:-1])
        if min(held.mean(), complete.mean()) < max(.08, 1.15*old.mean()):
            return None
        # Gains on backbeats must not conceal a loss on the other beats.
        withheld = np.arange(n)
        fold = (withheld+withheld//meter) % meter
        if any(held[fold == k].mean() < old[fold == k].mean() for k in range(meter)):
            return None
        sections = []
        for start, end in ((0, n//3), (n//3, 2*n//3), (2*n//3, n)):
            before = float(old[start:end].mean())
            unseen = float(held[start:end].mean())
            if unseen <= before:
                return None
            sections.append(dict(start=start, stop=end, old=before, new=unseen))
        validation.append(dict(view=view, old=float(old.mean()), new=float(held.mean()),
                               full=float(complete.mean()), sections=sections))
    return dict(quarters=full.tolist(), role=role, beats_per_bar=int(meter),
                bpm=float(60*rate*n/(full[-1]-full[0])), method='variable_search',
                fold_separation_samples=separation, validation=validation,
                held_out=leave.tolist(), shift_samples=(full-q).tolist(), scope='search_only')
