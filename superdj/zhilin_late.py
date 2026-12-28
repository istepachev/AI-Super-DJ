"""Source-relative phrase selection for DJ Zhilin. No library or project identifiers."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d


@dataclass(frozen=True)
class Phrase:
    peak: float
    retreat: float

    def covered(self, clean, exit_start):
        return (clean <= self.peak <= exit_start) & (self.retreat - exit_start <= 22.)

    def cost(self, clean, exit_start, length):
        """Scalar or vector cost in source seconds, excluding both transitions."""
        weight = 1. if length > 300 else .70
        return weight * (
            .108 * np.maximum(0., clean - (self.peak - 13.))
            + .135 * np.maximum(0., (self.peak + 10.) - exit_start)
            + .010 * abs(exit_start - self.retreat)
            + .043 * np.maximum(0., self.retreat - exit_start - 22.)
        ) + .031 * np.maximum(0., exit_start - self.retreat - 24.)


def locate(times, theme, duration):
    """Last sustained developed phrase and first sustained retreat after it.

    Theme is a smoothed, within-recording arrangement strength on a 0..1 scale.
    A late tie-break favours a reprise, but cannot make a silent outro win.
    """
    t = np.asarray(times, dtype=float)
    y = np.asarray(theme, dtype=float)
    if t.ndim != 1 or t.shape != y.shape or len(t) < 5 or duration <= 0:
        return None
    if not np.isfinite(t).all() or not np.isfinite(y).all() or np.any(np.diff(t) <= 0):
        return None
    idx = np.flatnonzero((t >= max(50., duration * (.52 if duration < 280 else .555)))
                         & (t <= min(duration - 12., duration * .94)))
    if not len(idx) or np.max(y[idx]) < .25 or np.ptp(y) < .02:
        return None
    k = idx[np.argmax(y[idx] + .112 * (t[idx] / duration - .5))]
    # A short accent on a steady chorus must not trigger its own exit.
    local = y[np.abs(t - t[k]) <= 6.]
    plateau = min(y[k], float(np.median(local)))
    weaker = (y < plateau - .098).astype(float)
    frames = max(1, int(round(4. / np.median(np.diff(t)))))
    sustained = uniform_filter1d(weaker, frames, mode="nearest") >= .75
    drop = np.flatnonzero((t > t[k] + 5.) & sustained)
    return Phrase(float(t[k]), float(t[drop[0]]) if len(drop) else duration - 2.)


def from_structure(row):
    """Fallback for the regular bar-wise analyser, without requiring stems."""
    length = float(row.get("duration", row.get("duration_seconds")))
    bars = row.get("structure") or []
    if length <= 210 or len(bars) < 8:
        return None
    times = np.asarray([s["time"] for s in bars], dtype=float)
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        return None
    t = np.arange(max(0., times[0]), min(length, times[-1]), .5)
    if len(t) < 16:
        return None

    def curve(name):
        values = np.asarray([s.get(name, 0.) for s in bars], dtype=float)
        y = np.interp(t, times, values)
        # Robust normalisation limits isolated fills, spikes and loud intros.
        return np.clip(y / max(1.e-8, np.percentile(y, 88)), 0., 1.)

    energy = curve("energy")
    tone = curve("tonal_activity_proxy")
    theme = energy * (.69 + .31 * tone) if tone.max() > 0 else energy
    return locate(t, gaussian_filter1d(theme, 10., mode="nearest"), length)
