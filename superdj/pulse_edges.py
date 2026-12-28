"""Sample localization for a sharp break over a continuing stereo signal.

A zero-phase energy envelope can start growing before the first changed
sample. Extrapolate ONLY the preceding samples and ask whether a unique break
exists at the same sample in both the input and separated drums. Do not use
this correction for gradual attacks or with a shifted, clipped or absent stem.
"""
from copy import deepcopy
from functools import lru_cache

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.signal import lfilter


@lru_cache(maxsize=24)
def _predictor(rate):
    # Polynomial prediction on the preceding fraction of a millisecond.
    # Discard the initial filter history. The current sample has weight one.
    n = max(7, round(.00042*rate))
    design = np.vander(-np.arange(1, n+1)/n, 4, increasing=True)
    return np.r_[1., -np.linalg.pinv(design)[0]]


def _residual(x, rate):
    # End at the sample under test, with no dependence on a later crest.
    return lfilter(_predictor(rate), [1.], x, axis=0)


def _find(residual, signal, start, stop, rate, *, reject_falls=False):
    width = round(.008*rate)
    if start < width+len(_predictor(rate)) or stop+width > len(signal):
        return None
    # Measure the background separately at every candidate sample. A
    # previous sixteenth can occupy the left edge of a short search window.
    segment = np.abs(residual[start-width:stop])
    energy = np.cumsum(segment**2,axis=0)
    energy = np.vstack([np.zeros((1,2)),energy[:-1]])
    noise = np.sqrt(np.maximum(1.e-10,(energy[width:]-energy[:-width])/width))
    prior_peak = maximum_filter1d(segment[:-1],width,axis=0,origin=(width-1)//2)[width-1:]
    limit = np.maximum(12.*noise,2.5*prior_peak)
    strong = np.flatnonzero((segment[width:] >= limit).any(axis=1))
    if reject_falls and len(strong) and strong[-1]-strong[0] > .001*rate:
        # The larger search can include the abrupt *end* of a previous
        # sound, or of this one. Reject decreases before testing uniqueness.
        sq = np.sum(signal[start-width:stop+width].astype(float)**2, axis=1)
        energy = np.r_[0., np.cumsum(sq)]
        prior = energy[strong+width]-energy[strong]
        after = energy[strong+2*width]-energy[strong+width]
        strong = strong[after > np.maximum(2*width*1.e-7, 2.5*prior)]
    if not len(strong) or strong[-1]-strong[0] > .001*rate:
        return None
    first = start+int(strong[0])
    # A distinct earlier change, an uneven prior or an isolated glitch is
    # not a clean leading edge. Require a continuing burst in both signals.
    old = signal[first-width:first].astype(float)
    new = signal[first:first+width].astype(float)
    floor = max(1.e-7, 2.5*float(np.mean(old*old)))
    if np.count_nonzero((new*new).mean(axis=1) > floor) < rate*.001:
        return None
    if np.mean(new*new) < floor:
        return None
    if np.max(abs(residual[first])) < .0006:
        return None
    return first, noise[strong[0]]


def _same_direction(left, right):
    norm = np.linalg.norm(left)*np.linalg.norm(right)
    return bool(norm and np.dot(left, right) >= .95*norm)


def _coherent_precursor(left, right):
    """Require a large signed innovation in both recordings.

    A centred or anti-phase transient can split its evidence equally
    between channels. Test its stereo projection before discarding it.
    This can move an existing onset by at most the short lookback. It
    cannot create a new event or relax the transfer tolerance.
    """
    if not _same_direction(left, right):
        return False
    if min(np.max(abs(left)), np.max(abs(right))) >= 5:
        return True
    a, b = np.linalg.norm(left), np.linalg.norm(right)
    return bool(min(a, b) >= 4.5 and np.hypot(a, b) >= 7.8
                and np.dot(left, right) >= .97*a*b)


def _weak_sample(x, at, rate):
    """Recheck one possible precursor against the local harmonic background.

    Fit only to prior PCM. Hold back 2 ms to measure extrapolation noise.
    Keep the solve bounded even for high-resolution native sources.
    """
    width = min(64, round(.0015*rate))
    check = round(.002*rate)
    past = x[at-round(.009*rate):at+1].astype(float)
    windows = np.lib.stride_tricks.sliding_window_view(past,width+1,axis=0)
    result = []
    for ch in range(2):
        u,v = windows[:,ch,:-1], windows[:,ch,-1]
        fit = u[:-check]
        gram = fit.T@fit
        ridge = max(1.e-12,np.trace(gram)*1.e-5/width)
        weights = np.linalg.solve(gram+np.eye(width)*ridge,fit.T@v[:-check])
        error = v[-check:]-u[-check:]@weights
        result.append(error[-1]/max(1.e-5,np.sqrt(np.mean(error[:-1]**2))))
    return np.array(result)


def _spatial_pickup(x, y, at, rate, offset):
    """Test one weak sample immediately before a coherent, noisy stroke.

    Learn the stereo direction from the *following* burst. Compare the held
    out sample against innovations along that direction in both signals.
    Estimate the joint noise directly, including its cross-covariance. Two
    correlated channels must not manufacture independent evidence.
    """
    size = round(.0015*rate)
    old = round(.014*rate)
    k = at-offset
    if k < old or k+size > len(y):
        return False
    burst = np.column_stack((x[at:at+size], y[k:k+size])).astype(float)
    burst -= burst.mean(axis=0)
    power = np.linalg.norm(burst,axis=0)
    if np.min(power)<1.e-4 or np.max(power)>4*np.min(power):
        return False
    eigen, directions = np.linalg.eigh(burst.T@burst)
    if eigen[-1] < .99*sum(eigen):
        return False
    direction = directions[:,-1]
    a, b = direction[:2], direction[2:]
    left, right = np.linalg.norm(a), np.linalg.norm(b)
    if min(left,right)<.45 or a@b < .985*left*right:
        return False
    pulse = burst@direction
    if abs(pulse[:-1]@pulse[1:]) > .55*(pulse@pulse):
        return False
    history = np.column_stack((x[at-old:at],y[k-old:k])).astype(float)
    width = min(64,size)
    windows = np.lib.stride_tricks.sliding_window_view(history,width+1,axis=0)
    check = round(.004*rate)
    past, current = windows[:,:,:-1], windows[:,:,-1]
    fit = past[:-check].transpose(1,0,2)
    transpose = fit.transpose(0,2,1)
    gram = transpose@fit
    ridge = np.maximum(1.e-12,np.trace(gram,axis1=1,axis2=2)*1.e-5/width)
    coef = np.linalg.solve(gram+np.eye(width)*ridge[:,None,None],
                           transpose@current[:-check].T[:,:,None])[:,:,0]
    residual = current[-check:]-np.einsum('nci,ci->nc',past[-check:],coef)
    if abs(residual[-1]@direction)<.88*max(np.linalg.norm(residual[-1]),1.e-6):
        return False
    def strength(z):
        return z[-1]/max(1.e-5,np.mean(z[:-1]**2)**.5)
    raw, stem = residual[:,:2]@a, residual[:,2:]@b
    u, v = strength(raw), strength(stem)
    return bool(u*v>0 and min(abs(u),abs(v))>=3. and abs(strength(raw+stem))>=5.2)


def _edge(original, isolated, left, right, rate, offset, *, reject_falls=False):
    x, dx = original
    y, dy = isolated
    a = _find(dx,x,left,right,rate,reject_falls=reject_falls)
    if a is None:
        return None
    b = _find(dy,y,left-offset,right-offset,rate,reject_falls=reject_falls)
    if b is None or abs(a[0]-b[0]-offset)>1:
        return None
    # If the first sample was weaker, accept it only when the two
    # independent background predictions show the same signed change.
    start = min(a[0],b[0]+offset)
    if not _same_direction(dx[start],dy[start-offset]):
        return None
    def surprise(i):
        return min(float(np.max(abs(dx[i])/a[1])),float(np.max(abs(dy[i-offset])/b[1])))
    if surprise(start) < 4:
        return None
    # A quiet first sample of a noisy attack can be followed by a second
    # small sample. Test the bounded leading interval from left to right.
    for i in range(max(left,start-round(.0001*rate)),start):
        if surprise(i)<1.7:
            continue
        early = _weak_sample(x,i,rate)
        peer = _weak_sample(y,i-offset,rate)
        if _coherent_precursor(early, peer):
            start = i
            break
    else:
        if (start>left and a[0]==b[0]+offset and surprise(start-1)>=1.7
                and _spatial_pickup(x,y,start,rate,offset)):
            start -= 1
    w = round(.006*rate)
    # Remove DC, do not force different stereo channels into mono.
    u = x[start:start+w].astype(float)
    v = y[start-offset:start-offset+w].astype(float)
    u -= u.mean(axis=0)
    v -= v.mean(axis=0)
    corr = float(np.sum(u*v)/max(1.e-16,np.linalg.norm(u)*np.linalg.norm(v)))
    if corr < .92:
        return None
    return start, surprise(start), corr


def refine_observed_edges(source, drums, events, rate, *, drum_start=0):
    """Refine a measured event, never create a new one in an empty cell."""
    result = deepcopy(events)
    if (not isinstance(drum_start,(int,np.integer)) or drum_start < 0
            or drum_start+len(drums)>len(source) or not isinstance(rate,(int,np.integer))
            or not 16000 <= rate <= 192000):
        raise ValueError('Incompatible rate or layer')
    within = round(rate*.010)
    # Compute only the local innovations, not a second full-song buffer.
    handle = within+round(.010*rate)
    for pos,row in enumerate(result):
        at = row.get('frame')
        if (at is None or not row.get('event') or row.get('clipped')
                or row.get('manual') or row.get('locked') or row['event'].get('tone_fit')
                or row['reason'] in ('digital_start','causal_edge')):
            continue
        if at-handle<drum_start or at+handle>drum_start+len(drums):
            continue
        x = source[at-handle:at+handle]
        y = drums[at-handle-drum_start:at+handle-drum_start]
        edge = _edge((x,_residual(x,rate)), (y,_residual(y,rate)),
                     handle-within,handle+within+1,rate,0)
        if edge is None:
            continue
        frame = int(at-handle+edge[0])
        if frame == at or any(2*abs(frame-row['guide']) >= abs(row['guide']-result[j]['guide'])
                              for j in (pos-1,pos+1) if 0<=j<len(result)):
            continue
        row.update(frame=frame, reason='causal_edge',
                   event=dict(method='causal_edge', offset=frame-row['guide'],
                              prior_frame=int(at), prior=row['event'],
                              prediction_ratio=edge[1], stereo_correlation=edge[2]))
    return result
