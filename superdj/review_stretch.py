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


def _staggered_plan(body, total, guard, width):
    """Try unequal periods when equal divisions fall between local peaks.

    This is only used for short, stationary centres that passed the energy,
    bandwidth and transient guards. Evaluate both channels separately. Keep
    each overlap inside the centre and the sum of all steps exactly total.
    """
    if len(body) > 6*width:
        return None

    cache = {}

    def sliding(values):
        cs = np.vstack((np.zeros((1, 2)), np.cumsum(values, axis=0)))
        return cs[width:] - cs[:-width]

    def match(step, cursor):
        # The second window starts at cursor or later in the unshifted
        # centre. Its paired window is exactly step samples to the right.
        if step not in cache:
            left, right = body[:-step], body[step:]
            score = 2*sliding(left*right) / (sliding(left*left+right*right)+1.e-16)
            joint = score.mean(axis=1)
            weakest = score.min(axis=1)
            cache[step] = np.where((weakest >= .50) & (joint >= .65),
                                   .5*(joint+weakest), -1.)
        scores = cache[step]
        if cursor >= len(scores):
            return None
        index = cursor+int(np.argmax(scores[cursor:]))
        if scores[index] < 0:
            return None
        return index, float(scores[index])

    best = None
    for count in range(2, 5):
        # One exceptional step. Bound the deviation of *every* step by
        # a third of the crossfade, including the exact integer remainder.
        low = max(width, (total-count*width//3+count-1)//count)
        high = min(len(body)-width, (total+count*width//3)//count)
        for regular in range(low, high+1):
            other = total-regular*(count-1)
            if not low <= other <= high:
                continue
            for index in range(count):
                plan, before, cursor = [], 0, guard
                for j in range(count):
                    step = other if j == index else regular
                    after = before+step
                    hit = match(step, max(0, cursor-guard-after))
                    if hit is None:
                        break
                    start, score = hit
                    pos = start+guard+after
                    plan.append((pos, before, after, score))
                    before, cursor = after, pos+width
                if before == total:
                    merit = min(p[-1] for p in plan)
                    if best is None or merit > best[0]:
                        best = (merit, plan)
    return best


def _sustain_plan(x, target, rate):
    """Only extend a sustained centre if both channels admit phase-aligned joins.

    This path does not apply to an attack, an abrupt break, or a silent span.
    Never move the source attacks to shorten a difficult time interval.
    """
    guard, width = round(.018*rate), round(.015*rate)
    total = target-len(x)
    available = len(x)-2*guard
    if total <= 0 or target>2*len(x) or available < 2*width:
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
        best = _staggered_plan(body, total, guard, width)
    if best is None:
        raise ValueError("No phase-coherent path through the sustained centre")
    return best[1], guard, width


def _extend_sustain(x, y, prepared):
    plan, guard, width = prepared
    total = len(y)-len(x)
    ramp = (.5-.5*np.cos(np.linspace(0,np.pi,width)))[:,None]
    cursor = 0
    for pos,before,after,_ in plan:
        end = pos+width
        y[cursor:pos] = x[cursor-before:pos-before]
        y[pos:end] = (1-ramp)*x[pos-before:end-before]+ramp*x[pos-after:end-after]
        cursor = end
    y[cursor:] = x[cursor-total:]
    if not np.array_equal(y[:guard],x[:guard]) or not np.array_equal(y[-guard:],x[-guard:]):
        raise RuntimeError("Protected attack moved")
    return len(plan)


def landmark_conflicts(landmarks, rate, *, allow_sustain=False, rigid_intervals=()):
    """Check measured intervals without loading or stretching any waveform.

    Report every incompatible pair for this particular transport. Boundaries
    and source measurements must already be supplied in integer samples.
    Rigid intervals are explicit zero-based edges between inner landmarks.
    Only exact positive translations need no intervening grain or crossfade.
    A pass cannot certify audio or the suitability of a different backend.
    """
    points = np.asarray(landmarks)
    if (not isinstance(rate, (int, np.integer)) or not 16000 <= rate <= 192000
            or points.dtype.kind not in "iu" or points.ndim != 2 or points.shape[1] != 2
            or np.any(points < 0) or np.any(points > np.iinfo(np.int64).max)):
        raise ValueError("Invalid landmark sample positions")
    gaps = np.diff(points.astype(np.int64, copy=False), axis=0)
    close = np.any(gaps < .060*rate, axis=1)
    try:
        protected = list(rigid_intervals)
    except TypeError as exc:
        raise ValueError("Expected rigid interval indices") from exc
    for i in protected:
        if (not isinstance(i, (int, np.integer)) or isinstance(i, (bool, np.bool_))
                or not 0 < i < len(gaps)-1):
            raise ValueError("A rigid interval must join two inner landmarks")
        if gaps[i, 0] <= 0 or gaps[i, 0] != gaps[i, 1]:
            raise ValueError("Both ends must use the same integer translation")
        close[i] = False
    compress = gaps[:, 0] > 1.85*gaps[:, 1]
    extend = gaps[:, 1] > (2.0 if allow_sustain else 1.85)*gaps[:, 0]
    return [dict(left=int(i), right=int(i+1), source_samples=int(gaps[i, 0]),
                 target_samples=int(gaps[i, 1]),
                 reason=("protected_interval" if close[i] else
                         "compression" if compress[i] else "extension"))
            for i in np.flatnonzero(close | compress | extend)]


def check_observed_spacing(rows, targets, rate, *, read_interval=None):
    """Predict conflicts when moving the supplied attacks onto a target grid.

    Keep original slot numbers even across missing hits. Check the measured
    pairs only, without inventing edges for trims or for any silent cells.
    """
    grid = np.asarray(targets)
    if (grid.ndim != 1 or grid.dtype.kind not in "iu" or len(rows) != len(grid)
            or np.any(grid < 0) or np.any(grid > np.iinfo(np.int64).max)
            or np.any(grid[1:] <= grid[:-1])
            or any(row['slot'] != i for i, row in enumerate(rows))):
        raise ValueError("Mismatched landmark grid")
    ids = [i for i, row in enumerate(rows)
           if row.get("frame") is not None and not row.get("clipped")]
    choices = [(rows[i]["frame"], int(grid[i])) for i in ids]
    conflicts = landmark_conflicts(choices or np.empty((0, 2), np.int64), rate)
    for error in conflicts:
        error['left_slot'] = ids[error.pop('left')]
        error['right_slot'] = ids[error.pop('right')]
    # Only the exceptional stretch can be rescued here. Never charge the
    # ordinary renderer with a failed bridge before testing the actual centre.
    checks, unresolved = [], []
    for gap in conflicts:
        if (read_interval is None or gap["reason"] != "extension"
                or gap["target_samples"] > 2*gap["source_samples"]
                or gap["source_samples"] > 2*rate):
            unresolved.append(gap)
            continue
        i, j = gap["left_slot"], gap["right_slot"]
        x = read_interval(int(rows[i]["frame"]), int(rows[j]["frame"]))
        if (not isinstance(x, np.ndarray) or x.shape != (gap["source_samples"], 2)
                or x.dtype.kind != "f" or not np.isfinite(x).all()):
            raise ValueError("Invalid source interval for sustained overlap")
        item = dict(left_slot=i, right_slot=j)
        try:
            plan, _, _ = _sustain_plan(x, gap["target_samples"], rate)
        except ValueError as exc:
            unresolved.append(gap)
            item.update(status="unsupported", message=str(exc))
        else:
            item.update(status="supported", merit=min(float(v[-1]) for v in plan),
                        shifts=[int(end-start) for _, start, end, _ in plan])
        checks.append(item)
    return dict(measured=len(ids), conflicts=conflicts, audio_checked=bool(checks),
                sustain_checks=checks, remaining_conflicts=unresolved,
                scope="review landmark spacing and exceptional sustained centres only")


def _prepare_landmarks(audio, landmarks, rate, allow_sustain, rigid_intervals):
    """Check all exceptional stretches before the first normal bridge."""
    points = np.asarray(landmarks)
    if (points.dtype.kind not in "iu" or points.ndim!=2 or points.shape[1]!=2
            or len(points)<2 or points[0,1]!=0 or points[0,0]<0 or points[-1,0]>len(audio)
            or not isinstance(rate, (int,np.integer)) or not 16000<=rate<=192000
            or audio.ndim!=2 or audio.shape[1]!=2 or audio.dtype.kind!='f'):
        raise ValueError("Invalid stereo source, rate or boundaries")
    points = points.astype(np.int64)
    if landmark_conflicts(points, rate, allow_sustain=allow_sustain, rigid_intervals=rigid_intervals):
        raise ValueError("Unsafe interval between measured attacks")
    trimmed = audio[points[0,0]:points[-1,0]]
    if not np.isfinite(trimmed).all() or np.max(np.abs(trimmed))>=1:
        raise ValueError("Clipped or non-finite input")
    plans = {}
    for i, ((s, t), (end, stop)) in enumerate(zip(points, points[1:])):
        if stop-t > 1.85*(end-s):
            try:
                plans[i] = _sustain_plan(audio[s:end], int(stop-t), rate)
            except ValueError as exc:
                raise ValueError(f"Landmarks {i} to {i+1}: {exc}") from exc
    return points, plans


def preflight_sustains(audio, landmarks, rate, *, allow_sustain=False, rigid_intervals=()):
    """Check critical wide stretches on both channels without rendering.

    Report the accepted seams for later inspection. No result from this
    function certifies ordinary joins, the mixed waveform or its export.
    """
    _, plans = _prepare_landmarks(audio, landmarks, rate, allow_sustain, rigid_intervals)
    return [dict(left=i, right=i+1, guard=int(guard), width=int(width),
                 shifts=[int(end-start) for _, start, end, _ in plan],
                 merit=min(float(p[-1]) for p in plan))
            for i, (plan, guard, width) in plans.items()]


def render_landmarks(audio, landmarks, rate, *, allow_sustain=False, rigid_intervals=()):
    """Translate source frames to deck frames, preserving both trim boundaries.

    The map must contain (source trim, 0), all inner anchors, then
    (exclusive source end, exclusive output end). Do not clamp, extrapolate,
    pad missing material or insert a beat at the beginning of a clip.
    An explicitly grouped pair retains its exact spacing and the complete
    intervening stereo audio. The guards on both outer sides still apply.
    """
    points, plans = _prepare_landmarks(audio, landmarks, rate, allow_sustain, rigid_intervals)
    out = np.empty((points[-1,1],2),dtype=audio.dtype)
    joins = 0
    for i, ((s, t), (end, stop)) in enumerate(zip(points, points[1:])):
        if i in plans:
            joins += _extend_sustain(audio[s:end], out[t:stop], plans[i])
        else:
            joins += _bridge(audio[s:end], out[t:stop], rate)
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
