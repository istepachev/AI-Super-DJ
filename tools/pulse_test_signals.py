"""Deterministic acoustic probes. Preserve the generator and RNG draw order."""
from __future__ import annotations

import numpy as np


def tones(*, seed, meter, mode, rate, step):
    """Known sample positions against partials, drift, noise and polarity changes."""
    rng = np.random.default_rng(seed)
    count = 16 * meter
    dt = step * np.linspace(.98, 1.02, count)
    grid = np.rint((.3 + np.r_[0, np.cumsum(dt[:-1])]) * rate).astype(int)
    length = grid[-1] + int(.32 * rate)
    time = np.arange(length) / rate
    signal = np.zeros((length, 2))
    labels = []
    for i, guide in enumerate(grid):
        if i % 9 in (1, 7) or (i % 5 == 0 and i > 16):
            labels.append([i, int(guide), None, -1])
            continue
        radius = round(.36 * rate * step)
        at = int(guide) + int(rng.integers(-radius, radius))
        kind = (i * 7 + 3) % 5
        labels.append([i, int(guide), at, kind])
        size = round(.070 * rate)
        t = np.arange(size) / rate
        if kind == 0:
            s = np.sin(2 * np.pi * (145*t - 675*t*t) + .08)
        elif kind == 1:
            s = np.sin(2 * np.pi * (80*t + 450*t*t) + .31)
        elif kind == 2:
            s = np.sin(2 * np.pi * 870*t + .18)
        elif kind == 3:
            s = rng.normal(0, .45, size)
        else:
            s = np.sin(2 * np.pi * 3350*t + .35)
        amplitude = .28 * (.45 if i % 4 == 3 else 1)
        ramp = [0, .00055, .0025][mode]
        s *= amplitude * np.exp(-t/.017) * np.clip((t + 1/rate) / max(1./rate, ramp), 0, 1)
        s *= np.clip((.07 - t)/.005, 0, 1)
        signal[at:at+size] += s[:, None] * [.85, (-1)**(i//9)]
    base = (.025*np.sin(2*np.pi*91*time) + .019*np.sin(2*np.pi*362*time)
            + .008*np.sin(2*np.pi*1114*time))[:, None]
    mix = signal + base*[1, .55] + rng.normal(0, .0009, signal.shape)
    layer = signal*[.91, .82] + base*.065 + rng.normal(0, .00065, signal.shape)
    return mix.astype("float32"), layer.astype("float32"), grid, labels


def inject(background, *, seed, meter, noise, amplitude):
    """Add known fronts to a local stereo excerpt and make a paired test layer."""
    rate = 48000
    rng = np.random.default_rng(seed)
    count = 16 * meter
    step = rng.uniform(.091, .154)
    lengths = np.rint(step * rate * np.linspace(.985, 1.015, count)).astype(int)
    grid = np.r_[0, np.cumsum(lengths[:-1])] + round(.31 * rate)
    width = int(grid[-1] + round(.40 * rate))
    mix = background[:width].astype("float64")
    if mix.shape != (width, 2) or not np.isfinite(mix).all():
        raise ValueError("Missing or invalid local test interval")
    rms = np.mean(mix*mix)**.5
    if rms <= .0005:
        raise ValueError("Insufficient signal in local test interval")
    mix *= noise/rms
    layer = rng.normal(0, .0007, mix.shape)
    labels = []
    for k, guide in enumerate(grid):
        length = round(rate*.062)
        t = np.arange(length)/rate
        if rng.uniform() < .20:
            labels.append([k, int(guide), None, "rest"])
            continue
        radius = round(.28 * lengths[k])
        at = int(rng.integers(guide-radius, guide+radius))
        kind = str(rng.choice(["kick", "snare", "percussion", "high", "hat"]))
        if kind == "kick":
            f0, f1 = rng.uniform(95, 210), rng.uniform(38, 81)
            body = np.sin(2*np.pi*(f1*t + (f0-f1)*.012*(1-np.exp(-t/.012))) + rng.uniform(.05, 1.2))
        elif kind == "percussion":
            body = np.sin(2*np.pi*rng.uniform(325, 1300)*t + rng.uniform(.2, 3))
        elif kind == "high":
            body = np.sin(2*np.pi*rng.uniform(2400, 8050)*t + rng.uniform(.3, 3))
        elif kind == "snare":
            body = rng.normal(0, .36, length) + .45*np.sin(2*np.pi*rng.uniform(175, 420)*t + .3)
        else:
            f = rng.uniform(5600, 10800)
            body = np.diff(rng.normal(0, .28, length+1)) + .1*np.sin(2*np.pi*f*t)
        rise = float(rng.choice([0., .00005, .00035, .0015]))
        level = amplitude * rng.uniform(.6, 1.2)
        body *= level*np.exp(-t/rng.uniform(.008, .028))*np.clip((t+1/rate)/max(1/rate, rise), 0, 1)
        body *= np.clip((.062-t)/.006, 0, 1)
        pan = rng.uniform(.15, 1.4)
        sign = rng.choice([-1, 1], p=[.2, .8])
        hit = body[:, None]*[np.cos(pan), np.sin(pan)*sign]
        mix[at:at+length] += hit
        layer[at:at+length] += hit*rng.uniform(.7, 1.15, 2)
        labels.append([k, int(guide), at, kind])
    return mix.astype("float32"), layer.astype("float32"), grid, labels
