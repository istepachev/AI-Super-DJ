"""Cross-check a measured tonal attack against a quiet, filtered drum stem.

A stationary harmonic or a clock match alone is insufficient. Verify a fresh
component and its stereo phase in two windows, and measure delay freely away
from the carrier. Signs can invert in a separated layer.
"""
import numpy as np
from scipy import fft

from .pulse_delay import _ramp_lag, displaced_rise, local_delay


def _trace(x, y, t, rate, ms):
    w = round(rate*ms/1000)
    n = fft.next_fast_len(3*w)
    tap = np.hanning(w)[:, None]

    def powers(z):
        return (abs(z)**2).sum(axis=1)

    def spectrum(z):
        return fft.rfft(z*tap, n=n, axis=0, workers=1)

    u, v = spectrum(x[t:t+w]), spectrum(y[t:t+w])
    freq = fft.rfftfreq(n, 1./rate)
    peak = float(freq[powers(u).argmax()])
    band = abs(freq-peak) < max(115., 1200./ms)
    xx = float(powers(u)[band].sum())
    yy = float(powers(v)[band].sum())
    if (xx < .52*powers(u).sum() or yy < .02*powers(v).sum()
            or not .001**2*xx <= yy <= 3.**2*xx):
        return
    px = float(powers(spectrum(x[t-w:t]))[band].sum())
    py = float(powers(spectrum(y[t-w:t]))[band].sum())
    growth = min(xx/max(px, 1.e-13), yy/max(py, 1.e-13))
    if growth < 6.:
        return
    coherence = np.vdot(u[band],v[band])/max(1.e-14, np.sqrt(xx*yy))
    if abs(coherence.real) < .6 or abs(coherence.imag) > .3:
        return
    return dict(window_ms=ms, peak_hz=peak, gain=float(np.sqrt(yy/xx)),
                change_db=float(10*np.log10(growth)), correlation=float(coherence.real),
                quadrature=float(coherence.imag))


def _band_clock(x, y, t, rate, peak, ms, lead):
    """Use only the surrounding spectrum for a free delay estimate."""
    pre = round(rate*lead*.001)
    post = round(rate*ms*.001)
    margin = round(.022*rate)
    reach = round(.018*rate)
    if t < pre+margin or t+post+margin > min(len(x), len(y)):
        return {}
    n = fft.next_fast_len(pre+post+2*margin)
    edge = round(.003*rate)
    fade = np.sin(np.linspace(0.,np.pi/2,edge))[:, None]**2

    def transform(z):
        z = z.astype(float)
        z[:edge] *= fade
        z[-edge:] *= fade[::-1]
        return fft.rfft(z, n=n, axis=0, workers=1)

    u = transform(x[t-pre:t+post])
    v = transform(y[t-pre-margin:t+post+margin])
    hz = fft.rfftfreq(n, 1./rate)
    outside = abs(hz-peak) > 800.
    evidence = {}
    for component in ("stereo", "side"):
        if component == "side":
            u, v = np.diff(u, axis=1), np.diff(v, axis=1)
        px, py = (abs(u)**2).sum(axis=1), (abs(v)**2).sum(axis=1)
        cross = (u.conj()*v).sum(axis=1)
        cross /= np.sqrt((px+1.e-11*px.max())*(py+1.e-11*py.max())+1.e-31)
        for low, high in ((60,2200), (7000,17000)):
            mask = (hz > low) & (hz < high) & outside
            if np.count_nonzero(mask) < 80:
                continue
            corr = fft.irfft(cross*mask, n=n, workers=1)[margin-reach:margin+reach+1]
            p = int(corr.argmax())
            scale = max(float(np.mean(corr**2))**.5, 1.e-14)
            other = abs(np.arange(len(corr))-p)*1.e6 > 250*rate
            z, gap = float(corr[p]/scale), float((corr[p]-corr[other].max())/scale)
            if z >= 5. and gap >= 1.5:
                evidence[component, low] = dict(window_ms=ms, lead_ms=lead, component=component,
                                              low_hz=low, lag=p-reach, z=z, margin=gap)
    return evidence


def _clock(x, y, t, rate, peak):
    delay = local_delay(x, y, t, rate)
    if delay:
        return delay if abs(delay["lag"])*1.e6 <= 50.*rate else None
    if peak < 1600.:
        return
    votes = {}
    for ms, lead in ((44,12), (64,20), (58,38)):
        for key, trial in _band_clock(x, y, t, rate, peak, ms, lead).items():
            votes.setdefault(key, []).append(trial)
    # Resolve competing frequency bands without looking at proximity to zero.
    # A cycle slip in one band can be highly repeatable in every crop.
    estimates = []
    for trials in votes.values():
        lags = [z["lag"] for z in trials]
        if len(lags) >= 2 and (max(lags)-min(lags))*1.e6 <= 50.*rate:
            estimates.append((float(np.median(lags)), trials))
    estimates.sort(key=lambda pair: pair[0])
    if len(estimates) < 2:
        return
    clusters = [[z for z in estimates if 0 <= (z[0]-dt)*1.e6 <= 125.*rate]
                for dt in sorted({v for v, _ in estimates})]
    best = max(map(len,clusters))
    groups = [z for z in clusters if len(z) == best]
    if best*2 <= len(estimates) or len(groups) != 1:
        return
    offsets = [dt for dt, _ in groups[0]]
    if max(map(abs,offsets))*1.e6 <= 100.*rate:
        return dict(lag=float(np.median(offsets)), matches=[m for _, rows in groups[0] for m in rows],
                    estimates=[dt for dt, _ in estimates])


def carrier_onset(x, y, t, rate):
    """A secondary witness for an already measured, stable source attack."""
    w = round(.012*rate)
    if (t < w or t+w > min(len(x),len(y))
            or np.max(abs(y[t:t+w])) < .0001 or np.max(abs(x[t:t+w])) < .003):
        return
    early, late = (_trace(x, y, t, rate, ms) for ms in (6,12))
    if not early or not late or abs(early["peak_hz"]-late["peak_hz"]) > 120.:
        return
    if early["correlation"]*late["correlation"] <= 0 or early["change_db"] < 10.:
        return
    f = late["peak_hz"]
    # A growing low sine is often music. Only accept that band when both
    # channels preserve a dominant new component and a well-defined delay.
    if f < 1600. and (f < 45. or f > 250. or any(
            z["gain"] < .18 or z["change_db"] < 15. or z["correlation"] < .95 for z in (early, late))):
        return
    ramp = _ramp_lag(x, y, t, rate)
    if not ramp or displaced_rise(ramp, rate):
        return
    evidence = _clock(x, y, t, rate, f)
    if evidence:
        return dict(method="carrier_onset", matches=[early, late], scene_delay=evidence, ramp=ramp)
