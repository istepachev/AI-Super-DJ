"""Mark a possible extra bass attack without adjudicating two different sounds.

This measurement is orthogonal to the primary onset and its protections.
A second low-frequency body is reported as an ambiguity, never a new vote.
"""
from __future__ import annotations

from . import onset_bass_profile as profile
from . import onset_low_body as body
from .onset_profile import checked_cell


def _locate(x, guide, half, prior, rate, shift):
    seed = body._search(x, guide, half, rate, shift, contrast=True)
    fit = profile.fit_group(x, guide, half, prior, rate, seed, body._VIEWS, "oriented_body")
    if fit is None:
        return
    _, parameters = profile.projected(x, seed["seed"], seed["axis"], fit["spectra"][1]["hz"], rate)
    fit["competing"] = body.repeated_body(x, guide, half, fit["frame"], seed["seed"], parameters, rate)
    return fit


def candidate(x, guide, width, prior, rate):
    """Two scan lattices per guide, each supporting four stereo fits and a projection."""
    cell = checked_cell(x, guide, width, prior, rate)
    if cell is None:
        return
    guide, _, prior, rate = cell
    step = round(.0005*rate)
    trials, rivals = [], []
    for dx in (0, -step, step):
        hit = profile.confirm(x, guide+dx, width, prior, rate, _locate)
        if hit is None:
            return
        if dx == 0:
            primary = hit["frame"]
        for scan in (hit, hit["alternative"]):
            rivals.append(scan["competing"])
        trials.extend(hit["trials"])
    if ((max(trials)-min(trials))*4000 > rate or
            any(2*abs(t-guide) >= width for t in trials)):
        return
    return dict(method="oriented_body", frame=primary, trials=trials, competing=rivals,
                advisory_only=True, playback_changed=False)
