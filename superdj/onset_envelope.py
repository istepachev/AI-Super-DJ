"""Predict one continuous voice handover and the broad level correction.

Only the two dry decks and optional voice estimates are inputs. Do not
import the choice of release, gain, limiter or retries from a rendered
transition. No metadata about the title, pair or rejected positions is used.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import mixing, onset_foreground as foreground
from .difficult_mix import voice_gains


def _presence(power, reference):
    relative = 10*np.log10(1.e-10+power/(reference+.00005))
    level = 10*np.log10(1.e-10+power)
    return np.clip((relative+18.)/13, 0, 1)*np.clip((level+41)/15, 0., 1.)


def _exchange(a, b, va, vb, rate, beats):
    # 40 ms activity windows select ONE exchange. Never treat a trough
    # inside each syllable as an invitation to turn the singer up or down.
    step = .04
    block = round(step*rate)
    duration = (len(a)-1)/rate
    if len(a) < rate:
        return None
    x, y, u, v = (foreground._power(z, block) for z in (a, b, va, vb))
    base = (x+y)*.5
    p, q = (_presence(z, base) for z in (u, v))
    collision = gaussian_filter1d(np.minimum(p, q), 1.)
    if np.sum(collision > .50)*step < .17 and collision.sum()*step < .32:
        return None
    width, gap = min(.34, .103*duration), min(.325, duration*.12)
    at = (np.arange(len(u))+.5)*step
    choices = np.arange(.125*duration, .84*duration, .025)
    # Block the outer product for unexpectedly long previews.
    loss = np.empty(len(choices))
    for k in range(0, len(choices), 32):
        ending = choices[k:k+32, None]
        fading = np.clip((at[None, :]-ending+width)/width, 0., 1.)
        waiting = np.clip((at[None, :]-ending)/(gap*1.5), 0., 1.)
        loss[k:k+32] = np.sum(fading*p+(1-waiting)*q, axis=1)*step
    out = np.interp(choices-width*.5, at, gaussian_filter1d(p, 1.9))
    inc = np.interp(choices+gap, at, gaussian_filter1d(q, 1.9))
    cost = .61*loss+1.6*out+1.43*inc+.47*abs(choices-.56*duration)
    phase = choices/(duration/beats)
    cost += .13*np.minimum(abs(phase-np.round(phase)), .5)
    finish = float(choices[np.argmin(cost)])
    start = max(.025, finish-width)
    arrival = min(duration-.055, finish+gap*1.35)
    return dict(method="continuous foreground recovery v1", frames=len(a), sample_rate=rate,
                outgoing_release_seconds=[start, finish],
                incoming_db_points=[[finish, -80.], [arrival, -3.], [min(arrival+.32, duration), 0.]])


def _level(estimate, a, b, rate):
    """Power loss measured across the active middle, limited to 2.8 dB."""
    block = rate//8
    if len(estimate) < 3*block:
        return estimate, 0.
    x, y, z = (foreground._power(v, block) for v in (a, b, estimate))
    centre = (np.arange(len(x))+.5)/len(x)
    ref = x*(1-centre)+y*centre
    active = ((ref > .015*np.quantile(ref, .80)) & (ref > 1.e-6)
              & (centre > .18) & (centre < .82))
    if not np.any(active):
        return estimate, 0.
    deficit = 10*np.log10((np.sum(ref[active])+1.e-9)/(np.sum(z[active])+1.e-9))
    db = float(np.clip(deficit-.4, 0., 2.8))
    if db < .18:
        return estimate, 0.
    t = np.linspace(0, 1, len(estimate), dtype=np.float32)
    gain = mixing.smooth(t/.27)*mixing.smooth((1.-t)/.27)*db
    return (estimate*10**(gain.astype("f")[:, None]/20.)).astype("f"), round(db, 4)


def predict(a, b, output, rate, *, voices=None, retention=.68):
    """Estimate before mastering. Keep both dry endpoints sample-aligned."""
    if type(rate) is not int or not 32000 <= rate <= 192000:
        raise ValueError("Invalid sample rate")
    if len(output) < 5 or (len(output)-1) % 4:
        raise ValueError("No complete beats")
    foreground._stereo(a, len(a))
    foreground._stereo(b, len(a))
    recipe = None
    if voices is not None:
        va, vb = voices
        for layer in (va, vb):
            foreground._stereo(layer, len(a))
        recipe = _exchange(a, b, va, vb, rate, (len(output)-1)//4)
    if recipe is not None:
        # Validate even when a detected exchange forbids any extra tail.
        foreground.check_retention(retention)
        out, inc = voice_gains(len(a), rate, recipe)
        vo, vi = va*out.astype("f"), vb*inc.astype("f")
        estimate, proof = foreground.probe(a-(va-vo), b-(vb-vi), output, rate,
                                            voices=(vo, vi), retention=0.)
    else:
        estimate, proof = foreground.probe(a, b, output, rate, voices=voices, retention=retention)
    corrected, db = _level(estimate, a, b, rate)
    foreground._stereo(corrected, len(a))
    if max(np.max(abs(corrected[0]-a[0])), np.max(abs(corrected[-1]-b[-1]))) >= .000025:
        raise ValueError("Prediction changed endpoints")
    return corrected, dict(proof, gain_db=db, exchange=recipe, mastered=False)
