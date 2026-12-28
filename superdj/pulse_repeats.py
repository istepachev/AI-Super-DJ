"""Cross-bar search for a repeated hit obscured in one stereo mixture.

Build references only from events already confirmed by the native pass.
Do not use a recovered cell as a new reference, even in a second pass.
"""
from collections import defaultdict
from copy import deepcopy

import numpy as np
from scipy.signal import sosfiltfilt

from .review_families import _mapmany
from .review_witness import _sos


def _rising(x, at, rate):
    # Compare attack and preceding energy rather than the loudest waveform
    # crest. Suppress e.g. a recurring bass oscillation with no attack.
    w = round(.012*rate)
    past = np.mean(x[at-w:at]**2)
    burst = np.mean(x[at:at+w]**2)
    return burst > max(1.e-7, 3*past)


def _bank_votes(patches, refs, missing, rate, reach, band):
    """Require the same unique peak in two signals and two window lengths."""
    centre = patches.shape[2]//2
    start = centre-round(.002*rate)
    votes = defaultdict(list)
    for peer, template in refs:
        if not _rising(template, centre, rate):
            continue
        search = patches.reshape(-1, *patches.shape[2:])
        found = []
        for width in (.012, .023):
            end = centre+round(width*rate)
            ref = template[start:end]
            tape = search[:, start-reach:end+reach]
            found.append(_mapmany(tape, ref, reach, rate).reshape(2, len(missing), 4))
        checks = np.stack(found, axis=1)
        valid = ((np.min(checks[..., 1], axis=(0, 1)) >= .48)
                 & (np.min(checks[..., 2], axis=(0, 1)) >= .09)
                 & (np.min(checks[..., 3], axis=(0, 1)) >= 6)
                 & (np.ptp(checks[..., 0], axis=(0, 1)) <= max(1, round(rate*.00010))))
        for j in np.flatnonzero(valid):
            scores = checks[:, :, j]
            # Keep a measured source lag, never a predicted metrical offset.
            lag = int(scores[0, 0, 0])
            if abs(lag) >= reach or not all(_rising(y, centre+lag, rate)
                                            for y in patches[:, j]):
                continue
            votes[missing[j]].append(dict(peer=peer, offset=lag, band=band,
                                         correlation=float(scores[..., 1].min()),
                                         margin=float(scores[..., 2].min())))
    return votes


def _select(hits, slot, bar, rate):
    independent = [v for v in hits if v['peer']//bar != slot//bar]
    tol = max(1, round(.00025*rate))
    clusters = []
    for vote in independent:
        group = [v for v in independent if abs(v['offset']-vote['offset']) <= tol]
        if len({v['peer']//bar for v in group}) >= 2:
            clusters.append(group)
    if not clusters:
        return None
    if np.ptp([v['offset'] for g in clusters for v in g]) > 2*tol:
        return None
    group = max(clusters, key=lambda g: len({v['peer']//bar for v in g}))
    pick = max(group, key=lambda v: v['correlation'])
    return dict(method='stereo_repeat', offset=pick['offset'], proof=group)


def recover_stereo_repeats(source, drums, rows, rate, *, drum_start=0, beats_per_bar=4):
    """Use the isolated template but require an actual rise in both recordings."""
    from .review_percussion import _check_inputs
    if (not isinstance(beats_per_bar, (int, np.integer)) or beats_per_bar not in (3,4)
            or not isinstance(drum_start, (int, np.integer)) or drum_start < 0
            or drum_start+len(drums)>len(source)):
        raise ValueError('Invalid meter or stem offset')
    ticks = _check_inputs(source, [r['guide'] for r in rows], rate, fast=True)
    _check_inputs(drums, ticks-drum_start, rate, fast=True)
    bar = 4*beats_per_bar
    pad = round(.10*rate)
    reach = min(int(.42*min(np.diff(ticks))), round(.052*rate))
    result = deepcopy(rows)
    for i, row in enumerate(rows):
        if row['slot'] != i or (row.get('event') and
                row.get('frame') != row['guide'] + row['event']['offset']):
            raise ValueError('Inconsistent observed frame')
    # Work locally in bounded batches. All indices remain global, including
    # the bar identities used for validation across batch boundaries.
    for first in range(0,len(rows),8*bar):
        for phase in range(4):
            stop = first+8*bar
            needed, known = [], []
            for i in range(max(0,first-4*bar)+phase,min(len(rows),stop+4*bar),4):
                row = rows[i]
                frame = row.get('frame')
                if row.get('event'):
                    if row['event']['method'] == 'stereo_repeat':
                        continue
                    if pad <= frame-drum_start <= len(drums)-pad:
                        known.append(i)
                elif (first <= i < stop and not row.get('clipped') and frame is None
                      and not row.get('locked') and not row.get('manual')
                      and pad <= ticks[i]-drum_start <= len(drums)-pad
                      and row.get('drum_peak_db', -140) >= -42):
                    needed.append(i)
            if not needed or len({i//bar for i in known}) < 2:
                continue
            votes = defaultdict(list)
            for band in [(80, 1300), (1200, min(.45*rate, 12000))]:
                filt = _sos(rate, *band)
                def patches(x, centres):
                    data = np.stack([x[t-pad:t+pad] for t in centres])
                    return sosfiltfilt(filt, data, axis=1)
                bank = np.stack([patches(source, ticks[needed]),
                                 patches(drums, ticks[needed]-drum_start)])
                ref = patches(drums, [rows[i]['frame']-drum_start for i in known])
                hits = _bank_votes(bank, zip(known, ref), needed, rate, reach, band)
                for i, peers in hits.items():
                    votes[i].extend(peers)
            for i, peers in votes.items():
                hit = _select(peers, i, bar, rate)
                if hit:
                    result[i].update(event=hit, frame=int(ticks[i]+hit['offset']),
                                     reason=hit['method'])
    return result
