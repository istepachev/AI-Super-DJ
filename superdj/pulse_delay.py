"""Confirm the relative delay of the recording and its drum layer.

A narrow carrier can falsely correlate against a neighbouring period. Test
the surrounding spectrum, without weighting by the carrier's amplitude.
This estimates local alignment, not an instrument or a new onset.
"""
import numpy as np
from scipy import fft


def _broadband(x, y, t, rate, ms, lead):
    pre = round(rate*lead*.001)
    post = round(rate*ms*.001)
    margin = round(.022*rate)
    reach = round(.018*rate)
    left = x[t-pre:t+post].astype(float)
    right = y[t-pre-margin:t+post+margin].astype(float)
    taper = np.sin(np.linspace(0., np.pi/2, pre))**2
    for z in (left, right):
        z[:pre] *= taper[:, None]
        z[-pre:] *= taper[::-1, None]
    n = fft.next_fast_len(len(right))
    u = fft.rfft(left, n, axis=0, workers=1)
    v = fft.rfft(right, n, axis=0, workers=1)
    px = (abs(u)**2).sum(axis=1)+1.e-14
    py = (abs(v)**2).sum(axis=1)+1.e-14
    weights = 1./np.sqrt((px+1.e-9*px.max())*(py+1.e-9*py.max()))
    corr = fft.irfft(weights*(u.conj()*v).sum(axis=1), n, workers=1)
    norm = np.sqrt((weights@px)*(weights@py))*2./n
    score = corr[margin-reach:margin+reach+1]/max(norm, 1.e-15)
    p = int(score.argmax())
    other = abs(np.arange(len(score))-p)*1.e6 > 250*rate
    gap = float(score[p]-score[other].max())
    if gap < .007 or (score[p] < .03 and gap < max(.012, .5*score[p])):
        return
    return dict(lag=p-reach, window_ms=ms, lead_ms=lead, correlation=float(score[p]), margin=gap)


def local_delay(x, y, t, rate):
    """Report a free, signed lag. Silence and disagreement give no estimate."""
    if t < round(.035*rate) or t+round(.067*rate) > min(len(x), len(y)):
        return
    end = t+round(.015*rate)
    # A true delay can exceed the duration of the first attack. Inspect
    # the complete search interval in the candidate layer before vetoing.
    reach = round(.018*rate)
    if np.max(abs(y[t-reach:end+reach])) < .0001 or np.max(abs(x[t:end])) < .003:
        return
    observations = []
    for ms, lead in ((24, 3), (44, 12), (32, 10)):
        proof = _broadband(x, y, t, rate, ms, lead)
        if proof:
            observations.append(proof)
    if len(observations) < 2:
        # A long lead can mask the quiet onset with the preceding decay.
        proof = _broadband(x, y, t, rate, 44, 4)
        if proof:
            observations.append(proof)
    if len(observations) < 2:
        return
    lags = [k["lag"] for k in observations]
    if (max(lags)-min(lags))*1.e6 <= 100*rate:
        return dict(lag=float(np.median(lags)), matches=observations)


def _ramp_lag(x, y, t, rate):
    """A fixed bed can hide the delay of a single tone. Fit its own rise."""
    pre = round(.004*rate)
    post = round(.008*rate)
    reach = round(.018*rate)
    if t < pre+reach or t+post+reach > min(len(x), len(y)):
        return
    u = x[t-pre:t+post].astype(float)
    v = y[t-pre-reach:t+post+reach].astype(float)
    from scipy.signal import correlate
    denom = np.cumsum(np.vstack((np.zeros((1, 2)), v*v)), axis=0)
    power = denom[len(u):]-denom[:-len(u)]
    cross = np.stack([correlate(z, r, mode="valid") for z, r in zip(v.T, u.T)], axis=1)
    floor = max(1.e-16, np.max(power)*1.e-12)
    score = np.sum(cross**2/np.maximum(power, floor), axis=1)/max(1.e-16, np.sum(u*u))
    p = int(np.argmax(score))
    return dict(lag=p-reach, fit=float(score[p]), aligned_fit=float(score[reach]))


def displaced_rise(ramp, rate):
    """Veto an identifiable, delayed attack even when the background matches."""
    return bool(ramp and abs(ramp["lag"])*1.e6 > 250.*rate and ramp["fit"] > .95
                and 1.-ramp["aligned_fit"] > 1.25*(1.-ramp["fit"]))

def waveform_needs_delay(matches, rate, source_method=None):
    """Require a second clock when the fine-lag test cannot decide.

    The waveform tolerance is 250 µs in either direction. A half-ms
    control can put two distinct answers exactly on opposite endpoints,
    also at rates where the control is rounded to a whole sample.
    Never decide that tie from the same matched signal. Variance and
    isolated-step proposals already require broadband support on replay.
    """
    if source_method in ("variance", "isolated_step"):
        return True
    step = round(.0005*rate)
    return any(2*abs(n) >= step for view in matches.values()
               for n in view["lag_samples"])


def aligned(x, y, t, rate, evidence, *, require=False):
    """Apply a timing veto. Local agreement cannot by itself create a hit."""
    if displaced_rise(_ramp_lag(x, y, t, rate), rate):
        return False
    delay = local_delay(x, y, t, rate)
    if not delay:
        return not require
    if abs(delay["lag"])*1.e6 > 125.*rate:
        return False
    evidence["broadband_delay"] = delay
    return True
