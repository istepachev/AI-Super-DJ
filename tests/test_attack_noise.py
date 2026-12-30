"""A new broadband event must dominate the precursor on both channels."""
from copy import deepcopy

import numpy as np
import pytest

from superdj.attack_noise import noise_boundary
from superdj.attack_refinement import audition
from superdj.attack_review import _counts


def _sound(rate, variant=0, spacing=.003):
    t = round(.1*rate)
    at = t+round(spacing*rate)
    rng = np.random.default_rng(1083)
    x = rng.standard_normal((round(.25*rate), 2))*.0003
    burst = rng.standard_normal((round(.012*rate), 1))*.065
    x[at:at+len(burst)] += burst*[1., -.47]
    if variant == 1:
        x = x[:, ::-1]
    elif variant == 2:
        x *= -.6
    return np.ascontiguousarray(x, dtype=np.float32), t, at


@pytest.mark.parametrize("rate", [44100, 48000, 96000])
@pytest.mark.parametrize("variant", [0, 1, 2])
def test_broadband_change_uses_measured_samples(rate, variant):
    x, anchor, at = _sound(rate, variant)
    original = x.copy()
    p = noise_boundary(x, anchor, rate, anchor)
    assert p is not None
    assert abs(p["frame"]-at)*4000 <= rate
    assert p["frame"] == p["trials"][0]
    assert len(p["trials"]) == 6
    assert max(p["trials"])-min(p["trials"]) <= rate/4000
    assert min(p["gains"]) >= 20
    assert np.array_equal(x, original)
    assert noise_boundary(x, at, rate, at) is None
    assert noise_boundary(x, anchor, rate, None) is None


@pytest.mark.parametrize("which", ["click", "silence", "continuous", "early", "edge",
                                   "nearby", "short_noise", "invalid"])
def test_one_click_ringing_or_an_existing_attack_cannot_move_a_marker(which):
    rate = 48000
    x, prior, at = _sound(rate)
    if which == "click":
        x[:] = 0
        x[at] = [1., -1.]
    if which == "silence":
        x[:] = 0
    if which == "continuous":
        x[:] = .1*np.sin(np.arange(len(x))[:, None]*.68)
    if which == "early":
        x[prior:at] = x[at:2*at-prior]
    if which == "edge":
        x = x[:at+1]
    if which == "nearby":
        prior = at-round(rate*.00025)
    if which == "short_noise":
        x[at+15:] = 0
    if which == "invalid":
        x[prior, 0] = np.nan
    assert noise_boundary(x, prior, rate, prior) is None


def test_rechecks_are_reconstructible_and_a_missing_order_is_invalid():
    rate = 48000
    x, prior, at = _sound(rate)
    p = noise_boundary(x, prior, rate, prior)
    probes = [noise_boundary(x, at+shift, rate, prior) for shift in (-24, 24)]
    row = dict(proposal=p, noise_rechecks=probes,
               source_rechecks=[n for r in probes for n in r["trials"]])
    assert _counts(row) == [6, 6, 6]
    for key in ("gains", "trials", "views"):
        bad = deepcopy(row)
        bad["noise_rechecks"][0][key].pop()
        with pytest.raises(ValueError):
            _counts(bad)
    row["proposal"]["views"][2]["order"] = 1
    with pytest.raises(ValueError):
        _counts(row)


def test_locked_precursor_never_moves():
    rate = 48000
    x, prior, _ = _sound(rate)
    x = np.pad(x, ((0, rate//2), (0, 0)))
    guides = np.array([prior+i*round(.125*rate) for i in range(4)])
    rows = [dict(reason="original_stereo", frame=int(g), slot=i, manual=True)
            for i, g in enumerate(guides)]
    cells = audition(x, guides, rows, rate)
    assert all(c["status"] == "protected" and c["first"] == c["original"] for c in cells)
