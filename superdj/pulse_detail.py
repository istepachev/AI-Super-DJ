"""Sub-sample fit of the leading envelope of a percussion hit.

Refine an *existing* observation only. Model a damped transient
independently in the original stereo pair and in the separated estimate.
For broadband noise require the same variance change at three search origins.
Neither the beat guide nor a reference waveform is an input to either fit.
The fitted amplitudes are discarded, never rendered into audio.
"""
from copy import deepcopy

import numpy as np
from scipy.optimize import least_squares

from .pulse_foreground import _broadband
from .pulse_ramp import _residual
from .review_percussion import _check_inputs


def _initial(samples, times, frequency):
    phase = frequency*times
    design = np.column_stack([np.sin(phase), np.cos(phase)])
    # Coarse starting points for a continuous fit, not allowed durations.
    widths = np.array([.05, .28, .70, 1.4, 2.45, 3.5])
    envelope = np.clip(times[None, :]/widths[:, None], 0., 1.)*np.exp(-times*.05)
    basis = envelope[:, :, None]*design[None, :, :]
    dual = basis.transpose(0, 2, 1)
    try:
        weights = np.linalg.solve(dual@basis, (dual@samples)[:, :, None])[:, :, 0]
    except np.linalg.LinAlgError:
        return None
    errors = ((basis@weights[:, :, None])[:, :, 0]-samples)**2
    j = int(np.argmin(np.sum(errors, axis=1)))
    if errors[j].mean() > .35 or max(abs(weights[j])) >= 10:
        return None
    return np.array([*weights[j], frequency, 0., .05, 0., widths[j]])


def _fit(samples, times, initial, *, background=None, bounds=None):
    t2 = np.square(times)

    def project(value):
        if background is None:
            return value
        return value-background@(background.T@value)

    def model(p, jac=False):
        sine, cosine, frequency, drift, decay, begin, rise = p
        phase = frequency*times+drift*t2
        sn, cs = np.sin(phase), np.cos(phase)
        ramp = (times-begin)/rise
        envelope = np.exp(-decay*times)
        shape = envelope*np.clip(ramp, 0., 1.)
        base = sine*sn+cosine*cs
        pred = base*shape
        if not jac:
            return project(pred)-samples
        delta = shape*(sine*cs-cosine*sn)
        change = -np.where((ramp > 0.) & (ramp < 1.), envelope*base/rise, 0.)
        return project(np.column_stack((sn*shape, cs*shape, times*delta, t2*delta,
                                        -times*pred, change, change*ramp)))

    low = [-10, -10, .08, -.10, -.02, -.47, .015]
    high = [10, 10, 60., .10, .45, .47, 4.5]
    return least_squares(model, initial, jac=lambda p: model(p, True),
                         bounds=(low, high) if bounds is None else bounds, max_nfev=20,
                         ftol=1.e-7, gtol=1.e-7, xtol=1.e-7)


def _tone(residual, rate):
    # Times in ms relative to the first detector, not the proposed beat.
    h = round(.006*rate)
    left = h-round(.00085*rate)
    right = h+round(.009*rate)
    bed = residual[:h-round(.001*rate)]
    strength = np.sqrt(np.maximum(np.mean(bed*bed, axis=0), 1.e-10))
    normalized = residual/strength
    body = normalized[h:right]
    val, vectors = np.linalg.eigh(body.T@body)
    if val[-1] < 100*len(body) or val[0] > .02*val[-1]:
        return None
    signal = normalized@vectors[:, -1]
    norm = np.sqrt(np.mean(signal[h:right]**2))
    sigma = np.sqrt(np.mean(signal[:len(bed)]**2))/norm
    if not 0 < sigma <= .04:
        return None
    spectrum = abs(np.fft.rfft(signal[h:right], n=rate//10))**2
    peak = int(np.argmax(spectrum[3:])+3)
    if peak > min(850, .045*rate) or spectrum[max(0, peak-18):peak+19].sum() < .77*spectrum.sum():
        return None
    samples = signal[left:right]/norm
    times = np.arange(left-h, right-h)*1000./rate
    initial = _initial(samples, times, 2*np.pi*max(peak*.01, .075))
    if initial is None:
        return None
    result = _fit(samples, times, initial)
    if not result.success:
        return None
    _, _, freq, drift, decay, begin, rise = result.x
    if (abs(begin) > .43 or not .12 <= rise <= 4.1 or freq+18*drift < .1
            or decay <= 0 or not np.isfinite(result.x).all()):
        return None
    error = np.sqrt(np.mean(result.fun**2))
    leading = np.sqrt(np.mean(result.fun[(times >= -.55) & (times <= rise+.2)]**2))
    if error > 1.8*sigma or leading > 2*sigma:
        return None
    # Reject ill-conditioned fits. Local curvature is a reliability
    # diagnostic, not a guarantee of absolute timing precision.
    try:
        var = np.linalg.inv(result.jac.T@result.jac)[5, 5]
    except np.linalg.LinAlgError:
        return None
    if not var > 0:
        return None
    se = np.sqrt(var)*max(sigma, error)
    if not se <= .027:
        return None
    # A discrete ramp is zero up to the last sample preceding the rise.
    return dict(first=float(begin*rate/1000+1), rise_ms=float(rise),
                frequency_hz=float(freq*1000/(2*np.pi)), slope=float(drift),
                error_ratio=float(error/sigma), leading_ratio=float(leading/sigma),
                sensitivity_us=float(se*1000))


def tone_estimate(x, y, frame, rate):
    """Return the phase fit even when the original sample was correct."""
    fits = []
    for signal in (y, x):
        obs = _tone(_residual(signal, frame, rate, .024), rate)
        if obs is None:
            return None
        fits.append(obs)
    a, b = fits
    if (abs(a["first"]-b["first"])*1.e6 > 50*rate
            or abs(a["rise_ms"]-b["rise_ms"]) > .08
            or abs(a["frequency_hz"]-b["frequency_hz"]) > 10
            or abs(a["slope"]-b["slope"]) > .006):
        return None
    weights = [1/max(2., f["sensitivity_us"])**2 for f in fits]
    delta = int(round(np.average([f["first"] for f in fits], weights=weights)))
    return delta, dict(layer=a, source=b, shift=delta)


def _agree(x, y, frame, rate):
    found = tone_estimate(x, y, frame, rate)
    if found and found[0] != 0 and abs(found[0])*1.e6 <= 250*rate:
        return found
    # A weak bass ramp can start before the first resolvable crest. Never
    # extrapolate a single fit past the fine adjustment range. Re-detect it
    # at its proposed start in both signals and keep the physical evidence.
    if found and -430*rate <= found[0]*1.e6 < -250*rate:
        delta, proof = found
        hit = frame+delta
        margin = round(.068*rate)
        if hit < margin or hit+margin > len(y):
            return None
        repeated = tone_estimate(x, y, hit, rate)
        if not repeated or abs(repeated[0])*1.e6 > 25*rate:
            return None
        fits = [result[k] for result in (proof, repeated[1]) for k in ('source', 'layer')]
        starts = [f['first']-delta for f in fits[:2]]+[f['first'] for f in fits[2:]]
        if (max(abs(v) for v in starts)*1.e6 > 25*rate
                or max(v['frequency_hz'] for v in fits) > 260
                or max(v['sensitivity_us'] for v in fits) > 15
                or min(v['rise_ms'] for v in fits) < .8):
            return None
        from .pulse_masked import _confirm
        evidence = _confirm(x, y, hit, rate)
        if len(evidence) < 2:
            return None
        return delta, dict(proof, recheck=repeated[1], support=evidence)
    return None


def _near_noise(x, y, at, rate):
    """Resolve a small multiband envelope delay from broadband innovation."""
    step = max(1, round(.00021*rate))
    votes = []
    for centre in (at, at-step, at+step):
        hit = _broadband(x, y, centre, rate)
        if hit is None or abs(hit[0]-at)*1.e6 > 250*rate:
            return None
        votes.append(hit[0])
    pos = sorted(votes)[1]
    if max(votes)-min(votes) > max(1, round(.00003*rate)) or pos == at:
        return None
    separate = _broadband(y, y, at, rate)
    if not separate or abs(pos-separate[0]) > max(1, round(.00004*rate)):
        return None
    return int(pos), dict(samples=[int(t-at) for t in votes],
                          layer_samples=int(separate[0]-at), shift=int(pos-at))


_TONES = ('verified_ramp', 'local_prediction', 'masked_waveform')
_BURSTS = ('multiband', 'bright_attack', 'stereo_rise', 'common_edge', 'verified_ramp')


def refine_attacks(source, drums, events, rate, *, drum_start=0):
    """Require a real prior rise. Never infer a missing event from a fit."""
    if (not isinstance(drum_start, (int, np.integer)) or drum_start < 0 or
            drum_start+len(drums) > len(source)):
        raise ValueError('Invalid percussion crop')
    ticks = _check_inputs(source, [row["guide"] for row in events], rate, fast=True)
    _check_inputs(drums, ticks-drum_start, rate, fast=True)
    x = source[drum_start:drum_start+len(drums)]
    result = list(events)
    for i, row in enumerate(events):
        event = row.get('event')
        if (i != row['slot'] or (event and
                row.get('frame') != int(ticks[i])+event['offset'])):
            raise ValueError('Inconsistent onset or clock')
        if (not event or event.get('tone_fit') or event.get('noise_fit') or row.get('clipped') or row.get('manual')
                or row.get('locked') or row.get('reason') != event.get('method')
                or row['reason'] not in _TONES+_BURSTS+('outer_transient',)):
            continue
        at = row['frame']-drum_start
        if at < round(.050*rate) or at+round(.012*rate) > len(drums):
            continue
        if any(not lane[at-round(.001*rate):at].any() for lane in (x, drums)):
            continue
        kind = row['reason']
        accepted = _agree(x, drums, at, rate) if kind in _TONES else None
        if accepted is not None:
            delta, proof = accepted
            key = 'tone_fit'
        elif kind in _BURSTS or kind == 'outer_transient':
            noise = _near_noise(x, drums, at, rate) if kind in _BURSTS else None
            if noise is None:
                from .pulse_bursts import noisy_pickup
                noise = noisy_pickup(x, drums, at, rate)
            if noise is None:
                continue
            pos, proof = noise
            delta = pos-at
            key = 'noise_fit'
        else:
            continue
        frame = row['frame']+delta
        if any((frame-result[j]['frame'])*(i-j) < .026*rate
               for j in (i-1, i+1) if 0 <= j < len(result)
               and result[j].get('frame') is not None):
            continue
        left = int(ticks[max(i, 1)]-ticks[max(0, i-1)])
        right = int(ticks[min(i+1, len(ticks)-1)]-ticks[min(i, len(ticks)-2)])
        if not -left < 2*(frame-int(ticks[i])) < right:
            continue
        updated = deepcopy(row)
        updated['frame'] = int(frame)
        updated['event']['offset'] = int(frame-ticks[i])
        updated['event'][key] = proof
        result[i] = updated
    return result
