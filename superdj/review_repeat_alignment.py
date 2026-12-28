"""Resolve neighbouring peaks of repeated drum sounds after a first render.

The raw source clock and the rendered clock may have different rates of
playback. Within the protected head of a hit their sample-to-sample
translation is exact. Use this only with sample-locked, uncompressed audio.
"""
from copy import deepcopy

import numpy as np
from scipy.signal import sosfiltfilt
from scipy.fft import rfft, irfft, next_fast_len

from .review_witness import _align, _sos, support


def _scan(windows, rate, start, end):
    """Align the first stereo window independently to all the other windows."""
    mid = windows.shape[1]//2
    a, b = mid+round(rate*start), mid+round(rate*end)
    radius = round(.010*rate)
    needle = windows[1:, a:b]
    tape = windows[0, a-radius:b+radius]
    # Lags 0 through 2*radius have full overlap even without padding.
    size = next_fast_len(len(tape))
    dots = rfft(tape, size, axis=0)*rfft(needle, size, axis=1).conj()
    corr = irfft(dots.sum(axis=2), size, axis=1)[:, :1+2*radius]
    power = np.r_[0., np.cumsum(np.sum(tape*tape, axis=1))]
    power = power[b-a:] - power[:a-b]
    energy = np.sum(needle*needle, axis=(1, 2))
    corr /= np.sqrt(np.maximum(energy[:,None]*power, 1.e-20))
    peak = corr.argmax(axis=1)
    value = corr[np.arange(len(peak)), peak]
    separate = abs(np.arange(corr.shape[1])-peak[:,None]) > round(.001*rate)
    other = np.max(np.where(separate, corr, -1.), axis=1)
    return np.column_stack((peak-radius, value, value-other))


def _pairs(windows, rate, refs, start=-.004, end=.012):
    metrics = np.stack([_scan(w, rate, a, b) for w in windows
                        for a,b in ((start,end),(-.002,.020))])
    hits = []
    for peer, checks in zip(refs, np.swapaxes(metrics, 0, 1)):
        lag, score, margin = checks.T
        if (np.ptp(lag) > .00013*rate or score.min() < .62 or margin.min() < .10
                or max(abs(lag)) >= .0095*rate):
            continue
        hits.append(dict(peer=peer, lag=int(lag[np.argmin(abs(lag-np.median(lag)))]),
                         score=float(min(score)), margin=float(min(margin))))
    return hits


def _consensus(hits, rate, *, beats_per_bar=4):
    # One representative per bar. Extra strokes can support the measured
    # lag, but a breakdown in one bar must not outvote several other bars.
    if len(hits) < 2:
        return None
    clusters = []
    for h in hits:
        near = [k for k in hits if abs(k['lag']-h['lag']) <= .00035*rate]
        best = {}
        for k in sorted(near, key=lambda hit: hit['score']):
            best[k['peer']//(4 * beats_per_bar)] = k
        reps = sorted(best.values(), key=lambda hit: hit['peer'])
        strength = sum(k['score'] for k in reps)
        clusters.append((len(reps), len(near), strength, reps))
    bars, count, strength, best = max(clusters, key=lambda item: item[:3])
    if bars < 2 or count < .60*len(hits) or strength/bars < .655:
        return None
    median = np.median([k['lag'] for k in best])
    peak = min(best, key=lambda k: (abs(k['lag']-median), -k['score']))
    shift = peak['lag']
    if (max(abs(k['lag']-shift) for k in best) > .00056*rate
            or any(abs(np.median([k['lag'] for k in group])-shift) > .0008*rate
                   for n, _, s, group in clusters if n >= .8*bars and s >= .8*strength)):
        return None
    return dict(shift=shift, reference=peak['peer'], matches=count, reps=best, strength=strength)


def _agreement(hits, rate, *, beats_per_bar=4):
    """Split by bar before choosing the two lags. Never pool the lag values."""
    if len(hits) < 6:
        return None
    bars = sorted({h['peer']//(4 * beats_per_bar) for h in hits})
    held = set(bars[1::2])
    train = _consensus([h for h in hits if h['peer']//(4 * beats_per_bar) not in held], rate, beats_per_bar=beats_per_bar)
    test = _consensus([h for h in hits if h['peer']//(4 * beats_per_bar) in held], rate, beats_per_bar=beats_per_bar)
    if not train or not test or abs(train['shift']-test['shift']) > .00024*rate:
        return None
    n = len(train['reps']) + len(test['reps'])
    count = train['matches'] + test['matches']
    quality = (train['strength'] + test['strength'])/n
    if count < 6 or n < .60*len(bars) or quality < .665:
        return None
    return dict(shift=train['shift'], reference=train['reference'], matches=count,
                total=len(hits), training=train['reps'], validation=test['reps'],
                validation_shift=test['shift'], bars=n, quality=quality)


def _support(source, drums, band, rate):
    matches = support(source, drums, rate)
    if len(matches) >= 2 or band[0] < 4500 or rate < 32000:
        return matches
    # Sharp metallic strokes can sit entirely inside the top passband.
    # Require both subbands independently instead of counting it twice.
    high = []
    for lo, hi in ((5000, 8000), (9500, 14000)):
        check = _align(source, drums, rate, lo, hi)
        if (not check or check['corr'] < .80 or check['gap'] < .14
                or abs(check['lag']) > .0001*rate):
            return []
        high.append(dict(check, upper=hi))
    return high


def _choice(source, drums, start, rows, t, suggested, rate, *, beats_per_bar=4):
    row = rows[t]
    pad = round(.051*rate)
    # Exclude the whole target bar, not just this note. Refine only
    # existing strokes with available samples on both sides.
    def ready(r):
        if not r.get('event') or r.get('clipped') or 'repeat_phase' in r['event']:
            return False
        return pad <= r['frame']-start <= len(drums)-pad
    if not ready(row):
        return None
    refs = [s for s in range(t%4, len(rows), 4)
            if s//(4 * beats_per_bar) != t//(4 * beats_per_bar) and ready(rows[s])]
    refs = sorted(refs, key=lambda s:(abs(s-t),s))[:64]
    if len(refs)<6 or len({s//(4 * beats_per_bar) for s in refs})<4:
        return None
    positions = np.array([rows[s]['frame'] for s in [t,*refs]], dtype=np.int64)
    ranges = positions[:,None] + np.arange(-pad,pad)
    waves = np.stack((source[ranges], drums[ranges-start]))
    groups = []
    for low,high in ((550,1900),(1900,4500),(4500,min(13500,.45*rate))):
        filtered = sosfiltfilt(_sos(rate,low,high), waves, axis=2)
        found = _agreement(_pairs(filtered,rate,refs),rate, beats_per_bar=beats_per_bar)
        if found is not None:
            groups.append(dict(band=[low,high],**found))
    if not groups:
        return None
    pick = max(groups,key=lambda g:(g['bars'],g['matches'],g['quality']))
    shift = pick['shift']
    if (not .0006*rate <= abs(shift) <= .0075*rate
            or abs(shift-suggested) > .00075*rate
            or any(abs(g['shift']-shift) > .0006*rate and
                   g['bars'] >= .65*pick['bars'] for g in groups)):
        return None
    if any(abs(row['frame']+shift-rows[n]['frame']) < .060*rate
           for n in (t-1,t+1) if 0<=n<len(rows) and rows[n].get('event')):
        return None
    width = round(.042*rate)
    mid = pad+shift
    checks = _support(*(w[0,mid-width:mid+width] for w in waves), pick['band'], rate)
    if len(checks)<2:
        return None
    return dict(shift=shift, observed=suggested, original_frame=row['frame'],
                matches=checks, vote=pick)


def refine_repeated_attacks(source, drums, events, rendering, rate, *, drum_start=0, beats_per_bar=4):
    """Use a remeasured two-channel deck to propose candidates for verification.

    All four arrays/timelines are held immutable. A disagreement alone can
    never create, remove or shift a hit. Already corrected events are frozen.
    Rendering is the output of analyze_percussion on the first deck render,
    measured at the corresponding sixteenths, with no source event hints.
    """
    if beats_per_bar not in (3, 4) or not isinstance(beats_per_bar, (int, np.integer)):
        raise ValueError("Expected 3 or 4 quarters per bar")
    if (not isinstance(rate,(int,np.integer)) or not 16000 <= rate <= 192000
            or not isinstance(drum_start,(int,np.integer)) or drum_start < 0
            or drum_start+len(drums)>len(source)
            or any(w.ndim!=2 or w.shape[1]!=2 or w.dtype.kind!='f'
                   or not np.isfinite(w).all() for w in (source,drums))):
        raise ValueError("Bad paired sample domain")
    if not events or len(events)%4 or len(events)!=len(rendering):
        raise ValueError("A complete pair of subdivision maps is required")
    for seq in (events,rendering):
        for t,entry in enumerate(seq):
            e = entry.get('event')
            if (entry.get('slot')!=t or not isinstance(entry.get('guide'),(int,np.integer))
                    or entry['guide']<0 or (t and entry['guide']-seq[t-1]['guide'] < .09*rate)
                    or (e and (not isinstance(e.get('offset'),(int,np.integer))
                               or not isinstance(entry.get('frame'), (int, np.integer))
                               or entry['frame'] < 0
                               or entry.get('frame') != int(entry['guide'])+int(e['offset'])))):
                raise ValueError("Invalid event reference")
    result = deepcopy(events)
    for t,(r,b) in enumerate(zip(events,rendering)):
        hit = r.get('event')
        other = b.get('event')
        if (t%4 == 0 or not hit or not other or 'phase' in hit or 'repeat_phase' in hit
                or r.get('clipped') or b.get('clipped')
                or r.get('reason') in ('sweep','fading_repeat','short_repeat')
                or not .0006*rate <= abs(other['offset']) <= .008*rate):
            continue
        proof = _choice(source,drums,drum_start,events,t,int(other['offset']),rate, beats_per_bar=beats_per_bar)
        if proof:
            new = result[t]
            new['frame'] = int(r['frame']+proof['shift'])
            new['event'].update(repeat_phase=proof,offset=new['frame']-int(r['guide']))
    return result


def _check_lag(stereo, target, peer, rate, band):
    """Remeasure a pair on the exported clock with a different search window."""
    from .source_deck_fronts import _match

    span = round(.044*rate)
    if min(target, peer) < span or max(target, peer)+span > len(stereo):
        return None
    a, b = [sosfiltfilt(_sos(rate, *band), stereo[pos-span:pos+span], axis=0)
            for pos in (target, peer)]
    radius = round(.009*rate)
    found = []
    for begin, end in ((-.001, .010), (-.002, .014)):
        left, right = span+round(begin*rate), span+round(end*rate)
        sample = b[left:right]
        if np.mean(sample**2) < 1.e-11:
            return None
        pos, c, runner = _match(a[left-radius:right+radius], sample, round(.001*rate))
        if c < .55 or c-runner < .10 or abs(pos-radius) >= radius-1:
            return None
        found.append((int(pos-radius), float(c), float(c-runner)))
    if abs(found[0][0]-found[1][0]) > .00018*rate:
        return None
    return dict(lag=found[1][0], windows=found)


def verify_repeated_attacks(before, after, rows, rate, *, beats_per_bar=4):
    """Verify only against held-out bars whose reference times did not move.

    Require at least two matching bars for each correction, and a reduction in
    median absolute error in the decoded deck. A failure blocks the export.
    """
    if beats_per_bar not in (3, 4) or not isinstance(beats_per_bar, (int, np.integer)):
        raise ValueError("Expected 3 or 4 quarters per bar")
    if (not isinstance(rate, (int, np.integer)) or not 16000 <= rate <= 192000
            or before.shape != after.shape or before.ndim != 2 or before.shape[1] != 2
            or any(w.dtype.kind != 'f' or not np.isfinite(w).all() for w in (before, after))):
        raise ValueError("Need two comparable stereo decks")
    changes = {n: r['evidence']['repeat_phase'] for n, r in enumerate(rows)
               if (r.get('evidence') or {}).get('repeat_phase')}
    summary = []
    for t, proof in changes.items():
        vote = proof['vote']
        reserved = {t//(4 * beats_per_bar), *(h['peer']//(4 * beats_per_bar) for h in vote['training'])}
        used = set()
        verified = []
        for h in vote['validation']:
            peer = h['peer']
            if (not 0 <= peer < len(rows) or t%4 != peer%4 or peer//(4 * beats_per_bar) in reserved
                    or peer//(4 * beats_per_bar) in used):
                raise ValueError("Invalid held-out repeat")
            used.add(peer//(4 * beats_per_bar))
            if peer in changes:
                continue
            a, b = [_check_lag(x, rows[t]['grid'], rows[peer]['grid'], rate,
                                vote['band']) for x in (before, after)]
            if a is not None and b is not None:
                verified.append(dict(peer=peer, before=a, after=b))
        if len(verified) < 2:
            raise ValueError(f"Too few fixed reference bars for slot {t}")
        old, new = [float(np.median([abs(p[which]['lag']) for p in verified]))
                    for which in ('before', 'after')]
        if new >= old or new > .0005*rate:
            raise ValueError(f"Unverified correction at slot {t}: {old} to {new}")
        summary.append(dict(slot=t, before=old, after=new, verified=verified))
    return summary
