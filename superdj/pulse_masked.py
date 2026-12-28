"""Corroborate attacks masked by a changing stereo accompaniment.

The separated track nominates an onset. The mixture must contain that
waveform at the same time over three nested durations. A grid position,
an energy maximum or the separator's confidence cannot supply a timestamp.
"""
from copy import deepcopy

import numpy as np
from scipy.signal import butter, lfilter, sosfilt

from .pulse_foreground import _contrast, _broadband
from .pulse_ramp import _arrival, _backtrack, _candidates, _residual
from .review_percussion import _check_inputs
from .source_deck_fronts import _match


def _layer(y, at, rate, history):
    h = round(history*rate)
    ref = round(.002*rate)
    z = y[at-h:at+round(.004*rate)].astype(float)
    base = np.sqrt(np.maximum(np.mean(z[:ref]**2, axis=0), 1.e-10))
    scores = np.max(abs(z)/base, axis=1)
    strong = np.flatnonzero(scores[ref:] > 5.5)+ref
    if not len(strong):
        return None
    k = int(strong[0])
    if (k < ref+round(.0003*rate) or k > h+round(.0018*rate) or
            k < h-round(.0037*rate) or np.mean(scores[k:k+round(.003*rate)] > 6) < .35):
        return None
    if scores[k] < 15:
        hit = _broadband(y, y, at, rate)
        if hit is not None:
            return hit[0]
        k = _backtrack((z,), k, rate, body=y[at:at+round(.016*rate)])
    return int(at+k-h)


def _step(x, y, at, rate):
    """Check a sharp new edge over a preceding, lower oscillation."""
    side = round(.001*rate)
    start = at-side
    steps = []
    for s in (x, y):
        delta = np.diff(s[start-1:at+side].astype(float), axis=0)
        prior = np.diff(s[start-round(.003*rate):start].astype(float), axis=0)
        power = (delta**2).mean(axis=1)
        pick = int(power.argmax())
        if power[pick] < max(.0001, 144*np.mean(prior**2)):
            return None
        steps.append((pick, delta[pick]))
    (i, a), (j, b) = steps
    if i != j or a@b < .95*np.linalg.norm(a)*np.linalg.norm(b):
        return None
    frame = start+i
    before = y[frame-2*side:frame].astype(float)
    after = y[frame:frame+2*side].astype(float)
    if np.mean(after**2) < 10*np.mean(before**2):
        return None
    return frame


def _early_ramp(y, frame, rate):
    """A decaying drum tail can mask the first quiet part of a new ramp."""
    side = round(.002*rate)
    prior = y[frame-2*side:frame-side].astype(float)
    if np.mean(prior**2) <= 1.e-6:
        return frame
    start = frame-round(.006*rate)
    found = []
    for duration in (.017, .022):
        z = _residual(y, frame, rate, duration)
        first = _arrival(z, rate)
        if first is None:
            return frame
        candidate = start+_backtrack((z,), first, rate)
        if not .00025*rate < frame-candidate < .0008*rate:
            return frame
        found.append(candidate)
    if max(found)-min(found) > .00008*rate:
        return frame
    return int(max(found))


def _distinct_layer(y, at, rate):
    """A new stroke may have a different pan from the previous decay.

    Measure the least active direction twice, before the candidate. Both
    fits must reveal the same sharp rise. This only nominates a time.
    Independent confirmation still uses the unprojected recordings.
    """
    pad = round(.029*rate)
    clip = y[at-pad:at+pad].astype(float)
    frames = []
    axes = []
    for span, end in ((.009, .0025), (.012, .004)):
        pre = clip[pad-round(span*rate):pad-round(end*rate)]
        levels, basis = np.linalg.eigh(pre.T@pre)
        if levels[1] < 1.e-5*len(pre) or levels[0] > .025*levels[1]:
            return None
        axis = basis[:, 0]
        if axes and abs(axes[0]@axis) < .995:
            return None
        axes.append(axis)
        signal = (clip@axis)[:, None]
        k = _layer(signal, pad, rate, .004)
        if k is None:
            k = _layer(signal, pad, rate, .008)
        if k is None or abs(k-pad) > round(.001*rate):
            return None
        width = round(rate*.005)
        floor = np.mean(signal[k-width:k]**2)
        rise = np.mean(signal[k:k+width]**2)
        if rise < max(1.e-5, 100*floor) or rise < 3*np.mean(signal[k+4*width:k+5*width]**2):
            return None
        frames.append(k)
    if np.ptp(frames)*1.e6 > 100*rate:
        return None
    return int(at-pad+max(frames))


def _layer_mark(y, lo, hi, rate, x=None):
    at = _contrast(y, lo, hi, rate)
    if at is None:
        at = _contrast(y, lo, hi, rate, sustained=True)
    if at is None:
        return None
    frame = _layer(y, at, rate, .004)
    if frame is None:
        frame = _layer(y, at, rate, .008)
    guard = round(.001*rate)
    if frame is None:
        # The maximum of the short-term contrast can precede a slow
        # ramp. Require agreement of two histories around a second,
        # longer contrast measurement. Neither position is a timestamp.
        alt = _candidates(y, lo, hi, rate)
        if alt is not None and abs(alt-at) <= .004*rate:
            checks = [_layer(y, alt, rate, s) for s in (.004, .008)]
            if None not in checks and np.ptp(checks)*1.e6 <= 100*rate:
                frame = max(checks)
    if frame is None or not lo+guard <= frame <= hi-guard:
        return None
    w = round(.005*rate)
    before = np.mean(y[frame-w:frame].astype(float)**2)
    burst = y[frame:frame+2*w].astype(float)**2
    tail = np.mean(y[frame+4*w:frame+6*w].astype(float)**2)
    power = np.mean(burst)
    if (power < max(1.e-5, 2.5*tail) or
            max(power, np.mean(burst[:w])) < 25*before):
        if x is not None:
            edge = _step(x, y, at, rate)
            if edge is not None and lo+guard <= edge <= hi-guard:
                return int(edge)
        return None
    candidate = _early_ramp(y, frame, rate)
    return int(candidate if candidate >= lo+guard else frame)


def _whiten(x, y, h, rate):
    """Estimate coloration before the attack. Apply one filter to both clips."""
    width = min(48, round(rate*.00075))
    before = x[h-round(.022*rate):h-round(.0018*rate)]
    stack = np.lib.stride_tricks.sliding_window_view(before, width+1, axis=0)
    design = stack[:, :, :-1].transpose(1, 0, 2)
    target = stack[:, :, -1].T
    dual = design.transpose(0, 2, 1)
    gram = dual@design
    ridge = np.maximum(np.trace(gram, axis1=1, axis2=2)*.0001, 1.e-8)
    gram += ridge[:, None, None]*np.eye(width)
    model = np.linalg.solve(gram, dual@target[:, :, None])[:, :, 0]

    def apply(signal):
        return np.column_stack([lfilter(np.r_[1., -coeff[::-1]], [1.], ch)
                                for ch, coeff in zip(signal.T, model)])

    return apply(x), apply(y)


def _spatial(x, y, h, rate):
    """Prefer the direction of the attack, suppressing the preceding bed."""
    bed = x[h-round(.014*rate):h-round(.002*rate)]
    gram = bed.T@bed
    gram.flat[::3] += max(np.trace(gram)*.001, 1.e-9)
    wanted = y[h:h+round(.009*rate)]
    axis = np.linalg.solve(gram, np.linalg.eigh(wanted.T@wanted)[1][:, -1])
    return axis/max(np.linalg.norm(axis), 1.e-9)


def _background(x, h, rate, horizon=.040):
    """Predict only from the preceding bed, with no post-attack regressors."""
    offsets = np.unique(np.rint(np.linspace(horizon, horizon+.007, 32)*rate).astype(int))
    frames = np.arange(h-round(.018*rate), h+round(.023*rate))
    past = np.stack([x[frames-k] for k in offsets], axis=-1)
    stop = h-round(.002*rate)
    result = x.copy()
    for j in range(2):
        matrix = past[:stop-frames[0], j]
        gram = matrix.T@matrix
        gram.flat[::len(gram)+1] += max(1.e-10, gram.trace()*.0001)
        weights = np.linalg.solve(gram, matrix.T@x[frames[0]:stop, j])
        result[frames, j] -= past[:, j]@weights
    return result


def _views(x, y, h, rate):
    yield 'full', 'raw', x, y
    p, q = _whiten(x, y, h, rate)
    yield 'residual', 'white', p, q
    yield 'slope', 'slope', np.diff(x, axis=0, prepend=x[:1]), np.diff(y, axis=0, prepend=y[:1])
    direction = _spatial(x, y, h, rate)
    a, b = (x@direction)[:, None], (y@direction)[:, None]
    yield 'spatial', 'raw', a, b
    r, s = p+.05*x, q+.05*y
    yield 'regularized', 'white', r, s
    yield 'focused', 'white', (r@direction)[:, None], (s@direction)[:, None]
    # A low kick often has a sharp unrelated hat above it. Use causal
    # band limiting on both sides, so neither side borrows future samples.
    for cutoff in (1500, 3600):
        sections = butter(2, cutoff, fs=rate, output='sos')
        u, v = (sosfilt(sections, t, axis=0) for t in (p, q))
        yield f'low_{cutoff}', 'band', u, v
        axis = _spatial(u, v, h, rate)
        yield f'low_focus_{cutoff}', 'spatial_band', (u@axis)[:, None], (v@axis)[:, None]
    yield 'bed_prediction', 'lagged', _background(x, h, rate), y
    yield 'short_bed', 'lagged', _background(x, h, rate, .024), y
    yield 'side', 'raw', np.diff(x, axis=1), np.diff(y, axis=1)
    u, v = _whiten(a, b, h, rate)
    sections = butter(2, 1300, fs=rate, output='sos')
    yield 'localized', 'spatial_band', sosfilt(sections, u, axis=0), sosfilt(sections, v, axis=0)
    # Accompaniment may hide the attack almost entirely in one channel.
    # Channel checks are alternatives to the corresponding stereo test,
    # never counted as independent left/right confirmations of the same kind.
    sections = butter(2, 1650, fs=rate, output='sos')
    u, v = (sosfilt(sections, t, axis=0) for t in (p, q))
    for j in (0, 1):
        yield f'channel_band_{j}', 'band', u[:, j:j+1], v[:, j:j+1]
        yield f'channel_{j}', 'raw', x[:, j:j+1], y[:, j:j+1]
    # A centred accent can cover one channel of a panned drum. Compare
    # its side channel after the same causal whitening and filtering.
    # This competes with the other projections, never an extra vote.
    yield 'side_band', 'spatial_band', np.diff(u, axis=1), np.diff(v, axis=1)
    yield from _cycles(x, y, p, q, h, rate)


def _cycles(x, y, p, q, h, rate):
    """Resolve adjacent cycles of a narrow-band ringing percussion hit.

    Estimate the period in the separated body, without using the guide.
    Attenuate the previous period equally in both recordings. The lag
    search still includes that period, all its neighbours and a zero lag.
    """
    body = y[h:h+round(.012*rate)]
    power = np.sum(abs(np.fft.rfft(body, n=rate//10, axis=0))**2, axis=1)
    peak = int(1+np.argmax(power[1:]))
    frequency = 10*peak
    if not 300 <= frequency <= 3000 or power[peak-12:peak+13].sum() < .55*power.sum():
        return
    delay = round(rate/frequency)
    sections = butter(2, max(1500, 1.4*frequency), fs=rate, output='sos')

    def suppress(t):
        out = t.copy()
        out[delay:] -= .5*t[:-delay]
        return out

    a, b = (sosfilt(sections, t, axis=0) for t in (p, q))
    direction = _spatial(a, b, h, rate)
    yield ('cycle_projection', 'spatial_band',
           suppress((a@direction)[:, None]), suppress((b@direction)[:, None]))
    channel = int(np.argmax((body**2).sum(axis=0)))
    u, v = (np.diff(t[:, channel:channel+1], axis=0, prepend=t[:1, channel:channel+1])
            for t in (x, y))
    yield ('cycle_slope', 'slope', suppress(sosfilt(sections, u, axis=0)),
           suppress(sosfilt(sections, v, axis=0)))


def _weighted_match(span, ref, rate):
    """Weighted, locally centred correlation with the same lag competitors.

    A low tone under the kick can pull the correlation peak towards the
    end. Weight the first lobe more heavily, retaining the full tail for
    an independent, unweighted check at the selected displacement.
    """
    age = np.maximum(np.arange(len(ref))-round(.002*rate), 0)
    weights = np.exp(-age/(.0025*rate))
    weights /= weights.sum()
    energy = np.correlate(np.sum(span*span, axis=1), weights, 'valid')
    mean = np.stack([np.correlate(s, weights, 'valid') for s in span.T], axis=1)
    power = np.maximum(0., energy-np.sum(mean**2, axis=1))
    centered = ref-weights@ref
    ref_power = np.sum(weights[:, None]*centered**2)
    dot = sum(np.correlate(s, c*weights, 'valid') for s, c in zip(span.T, centered.T))
    score = dot/np.sqrt(power*ref_power+1.e-20)
    pos = int(score.argmax())
    other = abs(np.arange(len(score))-pos) > round(.001*rate)
    return pos, float(score[pos]), float(score[other].max(initial=0.))


def _probe(x, y, h, rate, *, weighted=False):
    reach = round(.009*rate)
    proof = []
    for duration in (.0025, .006, .014):
        lo, hi = h-round(.002*rate), h+round(duration*rate)
        window = x[lo-reach:hi+reach]
        ref = y[lo:hi]
        if weighted:
            pos, corr, other = _weighted_match(window, ref, rate)
            aligned = window[pos:pos+len(ref)]
            if np.sum(aligned*ref) < .65*np.linalg.norm(aligned)*np.linalg.norm(ref):
                return None
        else:
            pos, corr, other = _match(window, ref, round(.001*rate))
        lag = int(pos-reach)
        if abs(lag)*1.e6 > 250*rate:
            return None
        proof.append((lag, corr, corr-other))
    if np.ptp([k for k, _, _ in proof])*1.e6 > 100*rate:
        return None
    score = min(s for _, s, _ in proof)
    front, body, tail = margins = [v[2] for v in proof]
    if (score >= .70 and min(margins) >= .025 and
            (max(front, body) >= .12 or min(body, tail) >= .10)):
        return proof
    if (score >= .88 and max(abs(v[0]) for v in proof) <= max(1, round(.00003*rate))
            and min(margins) >= .02 and front >= .07):
        return proof
    return None


def _confirm(x, y, frame, rate):
    h = round(.068*rate)
    left, right = [s[frame-h:frame+h].astype(float) for s in (x, y)]
    found = {}
    for name, mode, a, b in _views(left, right, h, rate):
        if mode in found:
            continue
        proof = _probe(a, b, h, rate)
        if not proof and name in ('full', 'low_1500', 'low_focus_1500', 'bed_prediction', 'localized'):
            proof = _probe(a, b, h, rate, weighted=True)
            name += '_centered'
        if proof:
            found[mode] = dict(view=name, lag_samples=[v[0] for v in proof],
                               min_correlation=round(min(v[1] for v in proof), 6),
                               min_margin=round(min(v[2] for v in proof), 6))
            if len(found) == 2:
                break
    return found

# Only revise detector receipts, never a user anchor or an unrelated
# observation. Envelope peaks may trail the physical rise by a few samples.
_EARLY = {'sweep', 'outer_sweep', 'outer_transient', 'multiband', 'stereo_rise',
          'common_edge', 'bright_attack', 'paired_edge', 'verified_ramp'}


def _eligible(row, frame, drum_start, y, rate, *, distinct=False):
    old = row.get('frame')
    if old is None:
        return not row.get('event')
    if not row.get('event') or row['reason'] not in _EARLY:
        return False
    diff = frame+drum_start-old
    if row['reason'] in ('paired_edge', 'verified_ramp'):
        if not .00020*rate < diff <= .006*rate:
            return False
        onset = y[frame:frame+round(.003*rate)].astype(float)
        lead = y[old-drum_start:frame].astype(float)
        return bool(len(lead) and np.mean(onset**2) > max(.0001, 400*np.mean(lead**2)))
    if distinct and row['reason'] in ('multiband', 'stereo_rise') and -.0008*rate < diff < -.0002*rate:
        return True
    if row['reason'] == 'stereo_rise' and -.001*rate < diff < -.0002*rate:
        before = y[frame-round(.003*rate):frame].astype(float)
        rise = y[frame:old-drum_start].astype(float)
        return (np.mean(rise**2) > 40*max(1.e-9, np.mean(before**2)) and
                np.mean(np.diff(rise, axis=0)**2) > 15*np.mean(np.diff(before, axis=0)**2))
    if row['reason'] in ('multiband', 'bright_attack') and -.0015*rate <= diff < -.00025*rate:
        before = y[frame-round(.003*rate):frame].astype(float)
        rise = y[frame:old-drum_start].astype(float)
        return np.mean(rise**2) > 12*max(1.e-9, np.mean(before**2))
    if not .00014*rate < diff <= .010*rate:
        return False
    # Reject two distinct attacks. The separated signal must still be
    # quiet between the earlier estimate and the new measured onset.
    prior = y[old-drum_start:frame].astype(float)
    main = y[frame:frame+round(.005*rate)].astype(float)
    if np.mean(prior**2)*20 <= np.mean(main**2):
        return True
    # A simultaneous sharp step above a decaying tone.
    if diff < .001*rate:
        delta = y[frame].astype(float)-y[frame-1]
        return np.mean(delta**2) > max(.0001, 10*np.mean(prior**2))
    return False


def recover_masked(source, drums, events, rate, *, drum_start=0):
    """Confirm only isolated pulses with a unique match in the original mix."""
    if (not isinstance(drum_start, (int, np.integer)) or drum_start < 0 or
            drum_start+len(drums) > len(source)):
        raise ValueError('Invalid percussion crop')
    guides = _check_inputs(source, [e['guide'] for e in events], rate, fast=True)
    _check_inputs(drums, guides-drum_start, rate, fast=True)
    x = source[drum_start:drum_start+len(drums)]
    rows = deepcopy(events)
    radius, margin = round(.073*rate), round(.068*rate)
    for i, row in enumerate(rows):
        guide = int(guides[i])
        if (i != row['slot'] or (row.get('event') and
                row.get('frame') != guide+row['event']['offset'])):
            raise ValueError('Inconsistent onset or clock')
        if (row.get('clipped') or row.get('locked') or row.get('manual') or
                (row.get('event') and row['reason'] not in _EARLY)):
            continue
        k = guide-drum_start
        # A louder crest inside a stroke cannot disprove an identical
        # first nonzero sample after digital silence in both recordings.
        if row.get('event'):
            prior = row["frame"]-drum_start
            lead = round(.003*rate)
            if (lead <= prior < len(drums) and
                    all(v[prior].any() and not v[prior-lead:prior].any() for v in (x, drums))):
                continue
        left = int(guides[max(i, 1)]-guides[max(0, i-1)])
        right = int(guides[min(i+1, len(guides)-1)]-guides[min(i, len(guides)-2)])
        lo, hi = k-min(radius, (left-1)//2), k+min(radius, (right-1)//2)
        if lo < margin or hi+margin > len(drums):
            continue
        at = _layer_mark(drums, lo, hi, rate, x)
        distinct = False
        if at is None or not _eligible(row, at, drum_start, drums, rate):
            if row.get('event') and row['reason'] not in ('multiband', 'stereo_rise'):
                continue
            peak = _contrast(drums, lo, hi, rate)
            if peak is None:
                continue
            at = _distinct_layer(drums, peak, rate)
            guard = round(.001*rate)
            if (at is None or not lo+guard <= at <= hi-guard or
                    not _eligible(row, at, drum_start, drums, rate, distinct=True)):
                continue
            distinct = True
        frame = int(at+drum_start)
        if any((frame-rows[j]['frame'])*(i-j) < round(.026*rate)
               for j in (i-1, i+1) if 0 <= j < len(rows) and rows[j].get('frame') is not None):
            continue
        if row.get("event") and row["reason"] in ("verified_ramp", "paired_edge"):
            # The quieter part of a low ramp may already be correctly
            # timed. A stronger later body is not evidence against a
            # consistent two-recording fit at the original timestamp.
            from .pulse_detail import tone_estimate
            fit = tone_estimate(x, drums, row["frame"]-drum_start, rate)
            if fit and abs(fit[0])*1.e6 <= 50*rate:
                continue
        views = _confirm(x, drums, at, rate)
        if len(views) < 2:
            from .pulse_bass import verify_bass
            views = verify_bass(x, drums, at, rate)
        # A clear sustained body may confirm a missing stroke, but its
        # slower resonance cannot replace an already measured leading edge.
        if len(views) < 2 and not row.get("event"):
            from .pulse_bass import verify_resonance
            views = verify_resonance(x, drums, at, rate)
        if len(views) < 2:
            continue
        event = dict(method='masked_waveform', offset=int(frame-guide), support=views)
        if distinct:
            event['spatial_rise'] = True
        if row.get('event'):
            event.update(prior=row['event'], prior_frame=int(row['frame']))
        row.update(reason=event['method'], frame=frame, event=event)
    return rows
