"""Meter-aware refinement of already measured percussive attacks.

Compare only the same sixteenth of other bars. Require an actual rise
and matching leading waveform, independent of the guide's distance.
All times are in samples. No sound is inserted at an empty position.
"""
from copy import deepcopy
from itertools import combinations

import numpy as np
from scipy.signal import sosfiltfilt

from .review_repeat_alignment import _agreement, _check_lag, _pairs
from .review_witness import _sos, support


def _validate(source, drums, rows, rate, drum_start):
    if (not isinstance(rate, (int, np.integer)) or not 16000 <= rate <= 192000
            or not isinstance(drum_start, (int, np.integer)) or drum_start < 0
            or not rows or len(rows) % 4
            or any(x.ndim != 2 or x.shape[1] != 2 or x.dtype.kind != 'f'
                   or not np.isfinite(x).all() for x in (source, drums))
            or len(drums) + drum_start > len(source)):
        raise ValueError("Invalid source, drum stem or time base")
    prev = None
    for t, r in enumerate(rows):
        if (r['slot'] != t or not isinstance(r['guide'], (int, np.integer))
                or not drum_start <= r['guide'] < drum_start + len(drums)
                or (prev is not None and int(r['guide']) - prev < .09 * rate)):
            raise ValueError("Invalid sixteenth clock")
        prev = int(r['guide'])
        if r.get('event') is None:
            continue
        off = r['event'].get('offset')
        if (not isinstance(off, (int, np.integer))
                or not isinstance(r.get('frame'), (int, np.integer))
                or not drum_start <= r['frame'] < drum_start + len(drums)
                or r['frame'] != prev + int(off)):
            raise ValueError("Invalid attack frame")


def _head(patch, peer, shift, rate):
    """Test the first three milliseconds separately from the long match."""
    mid = patch.shape[1] // 2
    w = round(.003 * rate)
    a = mid + shift
    x = patch[:, a:a+w]
    y = peer[:, mid:mid+w]

    def energy(x):
        return 10 * np.log10(1.e-14 + np.mean(x*x, axis=(1, 2)))

    ex, ey = energy(x), energy(y)
    rise = ex - energy(patch[:, a-w:a])
    expected = ey - energy(peer[:, mid-w:mid])
    dot = np.mean(x*y, axis=(1, 2))
    corr = dot / np.sqrt(10 ** ((ex + ey) / 10))
    return (float(min(corr)), float(min(rise)), float(min(expected)),
            float(max(abs(ex-ey))), float(min(ex)))


def _joint(a, b, rate):
    """Each vote comes from the same bar in both disjoint passbands."""
    joined = []
    other = {h['peer']: h for h in b}
    for x in a:
        y = other.get(x['peer'])
        if not y or abs(x['lag'] - y['lag']) > .00013 * rate:
            continue
        joined.append(dict(peer=x['peer'], lag=y['lag'], score=min(x['score'], y['score']),
                           margin=min(x['margin'], y['margin'])))
    return _agreement(joined, rate)


def _heads(pair, banks, lookup, t, vote, rate):
    checks = []
    for split in ('training', 'validation'):
        quality = []
        for band in pair:
            layer = banks[band]
            evidence = [_head(layer[:, lookup[t]], layer[:, lookup[e['peer']]],
                              e['lag'], rate) for e in vote[split]]
            corr, rise, expected, difference, level = np.median(evidence, axis=0)
            if (corr < .60 or rise < 4.5 or expected < 4.5
                    or difference > 9. or level < -56.):
                return None
            quality.append(dict(corr=float(corr), rise=float(rise), expected=float(expected),
                                difference=float(difference), level=float(level)))
        if max(q['corr'] for q in quality) < .80:
            return None
        checks.append(quality)
    return checks


def _pick(t, banks, lookup, rows, rate):
    p = lookup[t]
    refs = [u for u in lookup if u != t]
    idx = [p] + [lookup[u] for u in refs]
    metrics = {band: _pairs(layer[:, idx], rate, refs) for band, layer in banks.items()}
    choices = []
    for pair in combinations(banks, 2):
        vote = _joint(*(metrics[b] for b in pair), rate)
        if not vote:
            continue
        proof = _heads(pair, banks, lookup, t, vote, rate)
        if proof:
            choices.append(dict(shift=vote['shift'], bands=[list(b) for b in pair],
                                vote=vote, heads=proof))
    if not choices:
        return None
    pick = max(choices, key=lambda a: (a['vote']['bars'], a['vote']['quality']))
    shift = pick['shift']
    if (not .001 * rate <= abs(shift) <= .0075 * rate
            or any(abs(c['shift'] - shift) > .0005 * rate for c in choices)):
        return None
    frame = rows[t]['frame'] + shift
    if any(abs(frame - rows[n]['frame']) < .06 * rate for n in (t-1, t+1)
           if 0 <= n < len(rows) and rows[n].get('event')):
        return None
    return pick


def refine_bar_repeats(source, drums, events, rate, *, drum_start=0, beats_per_bar=4):
    """Use only other bars. Do not move clip boundaries or previous refinements."""
    if beats_per_bar not in (3, 4) or not isinstance(beats_per_bar, (int, np.integer)):
        raise ValueError("Expected 3 or 4 quarters per bar")
    _validate(source, drums, events, rate, drum_start)
    result = deepcopy(events)
    pad, width = round(.052 * rate), round(.042 * rate)
    band_list = ((550, 1900), (1900, 4500), (4500, min(13500, .45 * rate)))
    proposals = {}
    for position in range(4 * beats_per_bar):
        slots = [t for t in range(position, len(events), 4 * beats_per_bar)
                 if events[t].get('event') and not events[t].get('clipped')
                 and pad <= events[t]['frame'] - drum_start <= len(drums) - pad]
        if len(slots) < 7:
            continue
        for start in range(0, len(slots), 32):
            # Bound memory on long tracks. Keep a little context across batches.
            refs = slots[max(0, start-16):start+48]
            lookup = {slot: k for k, slot in enumerate(refs)}
            pts = np.array([events[k]['frame'] for k in refs], dtype='int64')
            pts = pts[:, None] + np.arange(-pad, pad)
            x = np.stack((source[pts], drums[pts-drum_start]))
            banks = {b: sosfiltfilt(_sos(rate, *b), x, axis=2) for b in band_list}
            for t in slots[start:start+32]:
                r = events[t]
                if (not t or r.get('reason') not in ('multiband', 'stereo_rise')
                        or any(name in r['event'] for name in ('phase', 'repeat_phase', 'bar_phase'))):
                    continue
                pick = _pick(t, banks, lookup, events, rate)
                if not pick:
                    continue
                a = pad + pick['shift']
                checks = support(*x[:, lookup[t], a-width:a+width], rate)
                if len(checks) < 2:
                    continue
                pick.update(matches=checks, original_frame=r['frame'])
                proposals[t] = pick
    for t, proof in proposals.items():
        # A reference used for fitting or checking must stay fixed.
        if any(x['peer'] in proposals for g in ('training', 'validation')
               for x in proof['vote'][g]):
            continue
        row = result[t]
        row['frame'] = int(row['frame'] + proof['shift'])
        row['event'].update(bar_phase=proof, offset=row['frame'] - int(row['guide']))
    return result


def verify_bar_repeats(before, after, rows, rate, *, beats_per_bar=4):
    """Remeasure on decoded stereo, with shorter windows in both bands."""
    if beats_per_bar not in (3, 4) or not isinstance(beats_per_bar, (int, np.integer)):
        raise ValueError("Expected 3 or 4 quarters per bar")
    if (not isinstance(rate, (int, np.integer)) or not 16000 <= rate <= 192000
            or before.shape != after.shape or before.ndim != 2 or before.shape[1] != 2
            or any(x.dtype.kind != 'f' or not np.isfinite(x).all() for x in (before, after))):
        raise ValueError("Expected comparable decoded decks")
    changed = {t: r['evidence']['bar_phase'] for t, r in enumerate(rows)
               if (r.get('evidence') or {}).get('bar_phase')}
    records = []
    for t, proof in changed.items():
        vote = proof['vote']
        used = {h['peer'] for h in vote['training']}
        if (t in used or len(proof['bands']) != 2 or proof['bands'][0][1] > proof['bands'][1][0]
                or rows[t]['frame'] != proof['original_frame'] + proof['shift']
                or len(used) < 2 or any(u in changed or u %(4 * beats_per_bar) != t %(4 * beats_per_bar)
                                        or not 0 <= u < len(rows) for u in used)):
            raise ValueError("Invalid bar fit")
        checks = []
        for item in vote['validation']:
            u = item['peer']
            if (u in changed or u in used or u %(4 * beats_per_bar) != t %(4 * beats_per_bar) or not 0 <= u < len(rows)
                    or rows[u]['role'] != 'drum'):
                raise ValueError("Invalid validation reference")
            used.add(u)
            pairs = []
            for band in proof['bands']:
                a, b = [_check_lag(x, rows[t]['grid'], rows[u]['grid'], rate, band)
                        for x in (before, after)]
                if not a or not b:
                    break
                if (abs(b['lag']) >= abs(a['lag']) or abs(b['lag']) > .0005 * rate
                        or abs(a['lag'] - b['lag'] - proof['shift']) > .00025 * rate):
                    raise ValueError(f"Unverified change at slot {t} against {u}")
                pairs.append(dict(band=band, before=a, after=b))
            if len(pairs) == 2:
                checks.append(dict(peer=u, comparisons=pairs))
        if len(checks) < 2:
            raise ValueError(f"Insufficient bar checks for slot {t}")
        records.append(dict(slot=t, shift=proof['shift'], verified=checks))
    return records
