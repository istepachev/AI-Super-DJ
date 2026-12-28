"""Additional rhythm evidence when the drum estimate is quiet.

A bass note and a percussive transient have different semantics. Keep this
map separate even if a musical attack lands exactly on a measured quarter.
Do not substitute these observations in the percussion approval tests.
"""
import numpy as np
from scipy.signal import sosfiltfilt

from .pulse_audit import _bank, scan_pulses
from .pulse_edges import refine_observed_edges
from .pulse_ramp import recover_gradual


def _aligned(source, layer, frame, rate, band):
    """Require a continuing rise on both signals and a shared stereo shape."""
    margin = round(.06 * rate)
    if frame < margin or frame + margin > len(source):
        return
    n = round((.025, .010, .006)[band] * rate)
    sos = _bank(rate)[band]
    pieces = []
    for signal in (source, layer):
        part = sosfiltfilt(sos, signal[frame-margin:frame+margin], axis=0)
        before = part[margin-n:margin]
        after = part[margin:margin+n]
        power = float(np.mean(after**2))
        if power < max(1.e-7, 6 * float(np.mean(before**2))):
            return
        # A single instantaneous pop does not establish a rhythmic note.
        if np.mean(after[n//2:]**2) < .08 * power:
            return
        pieces.append(after)
    a, b = pieces
    ratio = np.linalg.norm(b)/np.linalg.norm(a)
    match = np.sum(a*b)/(np.linalg.norm(a)*np.linalg.norm(b))
    if .25 <= ratio <= 1.7 and match >= .94:
        return float(match)


def instrumental_rises(source, layer, ticks, rate, *, instrument, beats_per_bar=4):
    """Measure instrumental changes even when a kick cannot be resolved.

    Only report a separate, contemporaneous rise in the same frequency band
    with matching phase. A constant bass bed, a separator-only pulse and an
    isolated amplitude maximum are insufficient. Envelope estimates retain
    their own evidence grade, even when repeatable across several crops.
    """
    if instrument not in ('bass', 'other') or source.shape != layer.shape:
        raise ValueError('Incompatible instrumental signal')
    original = scan_pulses(source, ticks, rate, beats_per_bar=beats_per_bar)
    isolated = scan_pulses(layer, ticks, rate, beats_per_bar=beats_per_bar)
    return _shared_rises(source, layer, rate, instrument, original, isolated)


def _shared_rises(source, layer, rate, instrument, original, isolated):
    rows = []
    for raw, peer in zip(original, isolated):
        row = dict(slot=raw['slot'], guide=raw['guide'], frame=None, event=None,
                   reason='no_shared_instrumental_rise', instrument=instrument)
        rows.append(row)
        if raw['reason'] == 'not_requested':
            row['reason'] = 'not_requested'
            continue
        matches = []
        for i, band in enumerate(('bass', 'mid', 'high')):
            if (instrument == 'bass') != (i == 0):
                continue
            for r in raw['evidence']:
                for p in peer['evidence']:
                    if (r['band'] != band or p['band'] != band or
                            abs(r['frame']-p['frame']) > .00075 * rate):
                        continue
                    corr = _aligned(source, layer, r['frame'], rate, i)
                    if corr is not None:
                        matches.append((r['frame'], corr, r, p))
        if not matches:
            continue
        if np.ptp([m[0] for m in matches]) > .001 * rate:
            row['reason'] = 'competing_instruments'
            continue
        frame, corr, r, p = min(matches, key=lambda m:m[0])
        method = 'instrumental_envelope'
        if (raw['reason']==peer['reason']=='digital_start'
                and raw['frame']==peer['frame']
                and abs(frame-raw['frame'])<=.006*rate):
            frame, method = raw['frame'], 'digital_start'
        row.update(frame=frame, reason=method,
                   event=dict(offset=frame-row['guide'],method=method,band=r['band'],
                              stereo_correlation=corr,source=r,estimate=p))
    refined = refine_observed_edges(source, layer, rows, rate)
    # Backtrack a supported rise only. Never turn a different attack from the
    # same broad interval into a note just because a regression fits it.
    pending = [v if v['event'] else dict(v, clipped=True) for v in refined]
    mapped = recover_gradual(source, layer, pending, rate)
    return [v if r['event'] else r for v, r in zip(mapped, rows)]


def measure_accompaniment(source, bass, other, ticks, rate, *, beats_per_bar=4, mask=None):
    """Look for physical bass, mid or high attacks in an aligned pair of stems.

    A partial query must not collapse the silent cells or alter the meter.
    Keep conflicting instruments separate. No drum observation is manufactured.
    """
    if source.shape != bass.shape or source.shape != other.shape:
        raise ValueError('Incompatible instrumental signals')
    raw = scan_pulses(source, ticks, rate, beats_per_bar=beats_per_bar, mask=mask)
    result = {}
    for name, layer in (('bass', bass), ('other', other)):
        stem = scan_pulses(layer, ticks, rate, beats_per_bar=beats_per_bar, mask=mask)
        result[name] = _shared_rises(source, layer, rate, name, raw, stem)
    return result


def rhythm_evidence(percussion, instruments, rate):
    """Collect the rhythm across layers. Never promote notes to drum receipts.

    Inputs must all use the same source clock, including crop origin.
    A measured drum takes precedence. A bass/mid/high accent may explain
    the pulse if there is no drum. A conflict has no unique onset.
    """
    if (set(instruments) != {'bass', 'other'} or
            not isinstance(rate, (int, np.integer)) or not 16000 <= rate <= 192000 or
            not percussion or len(percussion)%4 or
            any(len(seq) != len(percussion) for seq in instruments.values())):
        raise ValueError('Incompatible rhythm evidence')
    result = []
    for i, hit in enumerate(percussion):
        guide = hit['guide']
        if (not isinstance(guide, (int, np.integer)) or guide < 0 or
                (i and guide-percussion[i-1]['guide'] < .060*rate)):
            raise ValueError('Invalid rhythm clock')
        markers = {}
        layers = {'drums': hit, **{k: seq[i] for k, seq in instruments.items()}}
        for name, row in layers.items():
            if row['slot'] != i or row['guide'] != guide:
                raise ValueError('Mismatched rhythm clocks')
            at = row.get('frame')
            if row.get('clipped') or at is None:
                continue
            receipt = row.get('event')
            if (not isinstance(at, (int, np.integer)) or at < 0
                    or (receipt and at != guide+receipt['offset'])
                    or (not receipt and (row.get('reason') != 'repeatable' or row.get('votes', 0) < 2))
                    or any(2*abs(int(at)-int(guide)) >= abs(int(guide)-int(percussion[j]['guide']))
                           for j in (i-1, i+1) if 0 <= j < len(percussion))):
                raise ValueError('Invalid rhythm position')
            markers[name] = int(at)
        if 'drums' in markers:
            kind, frame = 'drums', markers['drums']
        elif not markers:
            kind, frame = 'unconfirmed', None
        elif (max(markers.values())-min(markers.values()))*1.e6 > 250*rate:
            kind, frame = 'competing_instruments', None
        else:
            kind = 'bass' if 'bass' in markers else 'other'
            frame = markers[kind]
        result.append(dict(slot=i, guide=int(guide), kind=kind, frame=frame,
                           offset_us=None if frame is None else (frame-guide)*1.e6/rate,
                           evidence=markers))
    return result
