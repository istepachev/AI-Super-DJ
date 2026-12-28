"""Offline, pitch-preserving transport of measured stereo attack positions.

Only source samples are used. The first and last boundaries are trims, not
detected hits. An inner landmark must be supplied by the caller's detector.
"""
import numpy as np
from scipy.signal import correlate

from .sample_locked_deck import locate_preserved_attack


def _similar_shift(x, pos, length, current, ideal, lo, hi):
    """Joint stereo normalized correlation. Never shift channels separately."""
    ref = x[pos+current:pos+current+length].astype(np.float64)
    window = x[pos+lo:pos+hi+length].astype(np.float64)
    corr = sum(correlate(a, b, "valid", method="fft") for a,b in zip(window.T, ref.T))
    cs = np.r_[0., np.cumsum(np.sum(window**2, axis=1))]
    energy = cs[length:] - cs[:-length]
    # The symmetric normalization penalizes changes in level.
    match = 2*corr / (energy + np.sum(ref**2) + 1.e-16)
    distance = (np.arange(lo,hi+1)-ideal)/max(1.,(hi-lo)/2)
    return lo + int(np.argmax(match - .20*distance**2))


def _finish(x, first, last, length, current, final):
    """Choose a low-difference seam for the final, exact translation."""
    a = x[first+current:last+current+length].astype(np.float64)
    b = x[first+final:last+final+length].astype(np.float64)
    power = np.mean((a-b)**2+.025*(a**2+b**2), axis=1)
    cs = np.r_[0., np.cumsum(power)]
    return first + int(np.argmin(cs[length:]-cs[:-length]))


def _bridge(x, y, rate):
    """Bridge two exact integer translations using overlapping stereo grains."""
    delta = len(x)-len(y)
    if not delta:
        y[:] = x
        return 0
    ms = rate/1000
    guard = round(18*ms)
    available = min(len(x),len(y))-2*guard
    width = min(round(19*ms),available//3)
    if width < round(6*ms):
        raise ValueError("Insufficient room between protected transients")
    ramp = (.5-.5*np.cos(np.linspace(0,np.pi,width)))[:,None]
    # With two very close attacks a long stretch cannot fit into one
    # legal join. Allocate several bounded shifts, moving each seam to
    # the quietest legal point while keeping both guards intact.
    if -delta > available-width:
        count = int(np.ceil(-delta/(available-width)))
        cursor = current = 0
        for index in range(1,count+1):
            nxt = round(delta*index/count)
            first = max(cursor,guard-nxt)
            last = len(x)-guard-width-current
            if first>last:
                raise ValueError("Cannot keep both attack guards intact")
            pos = _finish(x,first,last,width,current,nxt)
            end = pos+width
            y[cursor:pos] = x[cursor+current:pos+current]
            y[pos:end] = x[pos+current:end+current]*(1-ramp)+x[pos+nxt:end+nxt]*ramp
            cursor,current = end,nxt
        y[cursor:] = x[cursor+delta:]
        if (not np.array_equal(y[:guard],x[:guard]) or
                not np.array_equal(y[-guard:],x[-guard:])):
            raise RuntimeError("A join altered a protected attack")
        return count
    # Keep small corrections to one crossfade, spread tempo changes over time.
    count = min(max(1, round(available/(32*ms))),
                max(1, int(np.ceil(abs(delta)/(5*ms)))))
    hop = (len(y)-2*guard)/count
    radius = min(round(12*ms),round(hop*.35))
    cursor = current = cuts = 0
    for idx in range(1,count+1):
        if current == delta:
            break
        if idx == count:
            first = max(cursor, guard, guard-min(delta,current))
            last = min(len(y)-guard, len(x)-guard-max(delta,current))-width
            first = max(first,last-round(72*ms))
            if first > last:
                raise ValueError("Final join outside the protected interval")
            pos = _finish(x,first,last,width,current,delta)
            nxt = delta
        else:
            pos = round(guard+(idx-.5)*hop-width/2)
            ideal = round(delta*idx/count)
            left = max(guard-pos,ideal-radius)
            right = min(len(x)-guard-width-pos,ideal+radius)
            # Leave room for the last seam in both input and output. No
            # skipped or repeated grains may contain a protected onset.
            right = min(right, len(x)-guard-2*width-pos)
            if (pos < cursor or left>right or pos+current<guard or
                    pos+current+width > len(x)-guard):
                continue
            nxt = _similar_shift(x,pos,width,current,ideal,left,right)
            if nxt==current:
                continue
        end = pos+width
        y[cursor:pos] = x[cursor+current:pos+current]
        y[pos:end] = x[pos+current:end+current]*(1-ramp)+x[pos+nxt:end+nxt]*ramp
        current, cursor = nxt, end
        cuts += 1
    y[cursor:] = x[cursor+delta:]
    if (not np.array_equal(y[:guard],x[:guard]) or
            not np.array_equal(y[-guard:],x[-guard:])):
        raise RuntimeError("A join altered a protected attack")
    return cuts


def _extend_sustain(x, y, rate):
    """Only extend a sustained centre if both channels admit phase-aligned joins.

    This path does not apply to an attack, an abrupt break, or a silent span.
    Never move the source attacks to shorten a difficult time interval.
    """
    guard, width = round(.018*rate), round(.015*rate)
    total = len(y)-len(x)
    available = len(x)-2*guard
    if total <= 0 or len(y)>2*len(x) or available < 2*width:
        raise ValueError("Unusable centre between protected transients")
    body = x[guard:len(x)-guard].astype(float)
    # Require a stable bed, no new wide-band attack between the guards.
    w = max(1,round(.004*rate))
    derivative = np.diff(body,axis=0)
    levels = np.mean(derivative[:len(derivative)//w*w].reshape(-1,2*w)**2,axis=1)
    power = np.mean(body**2)
    if power < 1e-8 or np.mean(derivative**2) > .05*power or levels.max() > 6*np.median(levels):
        raise ValueError("A busy or silent centre cannot be extended safely")
    best = None
    for count in range(2,5):
        taps = [round(k*total/count) for k in range(count+1)]
        if min(np.diff(taps)) < width or max(np.diff(taps))+width>available:
            continue
        plan, cursor = [], guard
        for before, after in zip(taps,taps[1:]):
            # The two protective regions are outside every overlap in x and y.
            first = max(cursor,guard+after)
            end = len(x)-guard+before
            if end-first < width:
                break
            a, b = (x[first-p:end-p].astype(float) for p in (before,after))
            def sliding(values):
                c = np.vstack((np.zeros((1,2)),np.cumsum(values,axis=0)))
                return c[width:]-c[:-width]
            score = 2*sliding(a*b)/(sliding(a*a+b*b)+1.e-16)
            # Use the same splice for both channels. A good left match must
            # not hide a phase reversal on the right.
            joint = score.mean(axis=1)
            rank = .5*joint + .5*np.min(score,axis=1)
            k = int(np.argmax(rank))
            if score[k].min() < .50 or joint[k] < .65:
                break
            pos = first+k
            plan.append((pos,before,after,float(rank[k])))
            cursor = pos+width
        if len(plan)==count:
            merit = min(p[-1] for p in plan)
            if best is None or merit>best[0]:
                best = (merit,plan)
    if best is None:
        raise ValueError("No phase-coherent path through the sustained centre")
    ramp = (.5-.5*np.cos(np.linspace(0,np.pi,width)))[:,None]
    cursor = 0
    for pos,before,after,_ in best[1]:
        end = pos+width
        y[cursor:pos] = x[cursor-before:pos-before]
        y[pos:end] = (1-ramp)*x[pos-before:end-before]+ramp*x[pos-after:end-after]
        cursor = end
    y[cursor:] = x[cursor-total:]
    if not np.array_equal(y[:guard],x[:guard]) or not np.array_equal(y[-guard:],x[-guard:]):
        raise RuntimeError("Protected attack moved")
    return len(best[1])


def render_landmarks(audio, landmarks, rate, *, allow_sustain=False):
    """Translate source frames to deck frames, preserving both trim boundaries.

    The map must contain (source trim, 0), all inner anchors, then
    (exclusive source end, exclusive output end). Do not clamp, extrapolate,
    pad missing material or insert a beat at the beginning of a clip.
    """
    points = np.asarray(landmarks)
    if (points.dtype.kind not in "iu" or points.ndim!=2 or points.shape[1]!=2
            or len(points)<2 or points[0,1]!=0 or points[0,0]<0 or points[-1,0]>len(audio)
            or not isinstance(rate, (int,np.integer)) or not 16000<=rate<=192000
            or audio.ndim!=2 or audio.shape[1]!=2 or audio.dtype.kind!='f'):
        raise ValueError("Invalid stereo source, rate or boundaries")
    points = points.astype(np.int64)
    gaps = np.diff(points,axis=0)
    if (np.any(gaps<.060*rate) or np.any(gaps[:,0]>1.85*gaps[:,1])
            or np.any(gaps[:,1]>(2.0 if allow_sustain else 1.85)*gaps[:,0])):
        raise ValueError("Unsafe interval between measured attacks")
    trimmed = audio[points[0,0]:points[-1,0]]
    if not np.isfinite(trimmed).all() or np.max(np.abs(trimmed))>=1:
        raise ValueError("Clipped or non-finite input")
    out = np.empty((points[-1,1],2),dtype=audio.dtype)
    joins = 0
    for (s,t),(end,stop) in zip(points,points[1:]):
        bridge = _extend_sustain if stop-t > 1.85*(end-s) else _bridge
        joins += bridge(audio[s:end], out[t:stop], rate)
    return out, joins


def verify_landmarks(source, decoded, hits, rate):
    """Find unchanged stereo neighbourhoods again, with no access to the joins.

    Measure both a short and long window. A first attack at the trim boundary
    is tested forward only, against the untrimmed recording. Report uniqueness
    only within the searched region, never infer a strike from an empty cell.
    """
    verified = []
    for start, expected in hits:
        located = []
        for ms in (9,17):
            width = round(ms*rate/1000)
            pre = width if expected else 0
            ref = source[start-pre:start+width]
            if len(ref)!=pre+width or not np.any(ref[pre:]):
                raise ValueError("Missing reference waveform")
            origin = len(ref)//2-pre
            found = locate_preserved_attack(decoded,ref,expected+origin,round(.052*rate))
            if found is None:
                raise ValueError("Ambiguous or missing attack at frame %d"%expected)
            located.append(found-origin)
        if located!=[expected,expected]:
            raise ValueError("Measured attack moved on export")
        verified.append(int(located[0]))
    return verified
