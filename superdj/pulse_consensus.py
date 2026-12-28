"""Audit attacks against several analyses of the same unmodified waveform.

Estimates derived from the same recording are not independent recordings.
Agreement measures repeatability under a change of context, not accuracy
relative to a manually labelled ground truth.
"""
from numbers import Integral

import numpy as np


def _integer(x):
    if not isinstance(x, Integral) or isinstance(x, bool):
        raise ValueError('Expected an integer sample or index')
    return int(x)


def _select(votes, minimum, radius):
    """A compact majority with a unique observed medoid. No averaged times."""
    if len(votes) < minimum:
        return None
    candidates = []
    for i in range(len(votes) - minimum + 1):
        cluster = [p for p in votes[i:] if p[0]-votes[i][0] <= radius]
        if len(cluster) >= minimum:
            candidates.append(cluster)
    if not candidates:
        return None
    maximum = max(map(len, candidates))
    best = [c for c in candidates if len(c) == maximum]
    if best[-1][-1][0] - best[0][0][0] > radius:
        return None
    group = best[0]
    # Prefer a point corroborated directly by the original stereo recording
    # only when distances tie. The guide is never a tie breaker.
    frame = min(group, key=lambda v: (sum(abs(v[0]-q[0]) for q in group),
                                      not v[2], v[0]))[0]
    return frame, group


def context_consensus(passes, rate, *, beats_per_bar=4, max_span_us=750):
    """Compare disjoint analysis contexts on one physical sample clock.

    Each pass specifies start, stop and rows with LOCAL sample coordinates.
    Re-running the same crop is not another vote. No unknown cell receives a
    frame, even if all the neighbouring attacks are perfectly periodic.
    """
    rate = _integer(rate)
    meter = _integer(beats_per_bar)
    if (not 16000 <= rate <= 192000 or meter not in (3, 4)
            or not 3 <= len(passes) <= 9 or not 0 <= _integer(max_span_us) <= 1000):
        raise ValueError('Invalid analysis rate, meter, context count or span')
    radius = int(rate*max_span_us//1000000)
    minimum = len(passes)//2+1
    ordered = sorted(passes, key=lambda p: (_integer(p['start']), _integer(p['stop'])))
    if len({p['start'] for p in ordered}) != len(ordered):
        raise ValueError('Repeated separation origin')
    count = len(ordered[0]['rows'])
    if (not count or count % 4 or any(len(p['rows']) != count for p in ordered)
            or any(p['start'] < 0 or p['stop'] <= p['start'] for p in ordered)):
        raise ValueError('Invalid analysis windows')
    result = []
    ticks = [_integer(r['guide'])+ordered[0]['start'] for r in ordered[0]['rows']]
    if any(b-a < rate*.06 for a,b in zip(ticks,ticks[1:])):
        raise ValueError('Invalid guide spacing')
    for i, tick in enumerate(ticks):
        votes = []
        step = min(abs(ticks[k]-tick) for k in (i-1, i+1) if 0 <= k < count)
        for p in ordered:
            row = p['rows'][i]
            if (_integer(row['slot']) != i or _integer(row['guide']) + p['start'] != tick
                    or not p['start'] <= tick < p['stop']):
                raise ValueError('Source clock mismatch across contexts')
            event = row.get('event')
            if event is None:
                if row.get('frame') is not None:
                    raise ValueError('Missing evidence for reported frame')
                continue
            frame = p['start']+_integer(row['frame'])
            if (not p['start'] <= frame < p['stop'] or frame-tick != _integer(event['offset'])
                    or 2*abs(frame-tick) >= step):
                raise ValueError('Invalid attack assignment')
            if not row.get('clipped'):
                votes.append((frame, p['start'], bool(event.get('raw_agreement'))))
        votes.sort()
        selected = _select(votes, minimum, radius)
        beat, cell = divmod(i, 4)
        item = dict(slot=i, bar=1+beat//meter, beat=1+beat%meter, cell=cell, guide=int(tick),
                    frame=None, contexts=len(ordered), observed=len(votes),
                    frames=[int(t[0]) for t in votes], votes=0,
                    reason='competing_fronts' if len(votes) >= minimum else
                           'weak_support' if votes else 'no_verified_rise')
        if selected is not None:
            frame, group = selected
            span = int(group[-1][0]-group[0][0])
            item.update(frame=int(frame), votes=len(group), starts=[int(t[1]) for t in group],
                        offset_samples=int(frame-tick), offset_us=(frame-tick)*1.e6/rate,
                        span_samples=span, span_us=span*1.e6/rate, reason='repeatable')
        result.append(item)
    return result


def minimum_preroll(rate):
    """Minimum real samples for five distinct origins and a 100 ms handle."""
    return (rate+9)//10 + 4*((17*rate+999)//1000)


def analysis_windows(ticks, rate, length):
    """Deterministic crop boundaries on the original recording clock."""
    q = np.asarray(ticks)
    rate, length = _integer(rate), _integer(length)
    if (q.ndim != 1 or q.dtype.kind not in 'iu' or not len(q) or len(q)%4
            or q[0] < 0 or q[-1] >= length or not 16000 <= rate <= 192000
            or np.any(np.diff(q.astype(np.int64)) < rate*.06)):
        raise ValueError('Invalid analysis positions')
    # No artificial padding when the material starts near the first beat.
    left, right = int(q[0]), int(q[-1])
    handle = min(left, 6*rate)
    if handle < rate//2:
        # Real intros can begin less than half a second into a recording.
        # Preserve at least 100 ms before the first attack and separate
        # successive crop origins by at least one 17 ms matching window.
        margin = handle - (rate+9)//10
        if handle < minimum_preroll(rate):
            raise ValueError('Insufficient distinct pre-roll for a context comparison')
        for i, ahead in enumerate((5, 2, 3, 6, 4)):
            yield i*margin//4, min(length, right+ahead*rate)
        return
    origins = set()
    for n, (back, ahead) in enumerate(((4,5), (2,2), (1,3), (3,6), (6,4))):
        start = (left//rate-back)*rate if n==0 else left-back*rate
        if start < 0 or start in origins:
            start = max(0, left-round(handle*(1.-.17*n)))
        if start in origins:
            continue
        origins.add(start)
        stop = min(length, (right//rate+ahead)*rate if n==0 else right+ahead*rate)
        yield start, stop
