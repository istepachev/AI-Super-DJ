"""A pitched transient, a prior broad-band maximum and the grid can all differ."""
from copy import deepcopy
import json

import numpy as np
import pytest

from superdj.attack_sweep import bass_sweep, valid_sweep


def low_note(rate, length=.00093, depth=145., top=202., sign=-1., shift=0.):
    at = round(rate*(.15+shift))
    clock = round(.15*rate)
    out = np.random.default_rng(59).normal(0., .000003, (2*clock, 2))
    t = np.arange(len(out)-at)/rate
    phase = (top-depth)*t + depth*.010*(1-np.exp(-t/.010))
    wave = .2*np.sin(2*np.pi*phase+.69)*np.exp(-51*t)
    wave *= np.minimum(1., (np.arange(len(wave))+1)/max(1, round(length*rate)))
    out[at:] += wave[:, None]*[1., sign*.74]
    return out.astype("float32"), clock, at, at+round(.004*rate)


@pytest.mark.parametrize("rate", [22050, 32000, 44100, 48000, 96000, 192000])
@pytest.mark.parametrize(("length", "delay"), [(.00035, .016), (0., -.023), (.0012, .005)])
def test_resolve_two_corners_or_one_step_at_actual_sample_rate(rate, length, delay):
    x, centre, t, prior = low_note(rate, length=length, shift=delay)
    prev = x.copy()
    p = bass_sweep(x, centre, round(rate*.06), rate, prior)
    assert p is not None and valid_sweep(p)
    assert p["frame"] == t and all(v == t for v in p["trials"])
    assert all(v["length"] == round(rate*length) for v in p["views"])
    assert json.loads(json.dumps(p, allow_nan=False)) == p
    assert np.array_equal(prev, x)


def test_another_bass_in_the_same_cell_blocks_automatic_preference():
    rate = 48000
    x, c, t, p = low_note(rate, shift=-.04)
    y, _, _, _ = low_note(rate, sign=1., shift=.04)
    assert bass_sweep(x, c, 3072, rate, p) is not None
    assert bass_sweep(y, c, 3072, rate, p) is not None
    assert bass_sweep(x+y, c, 3072, rate, p) is None


def test_a_drum_must_grow_sweep_and_decay():
    rate = 48000
    x, c, t, p = low_note(rate)
    for signal in (x[::-1], np.zeros_like(x), low_note(rate, depth=0.)[0],
                   low_note(rate, depth=-130., top=81.)[0], low_note(rate, top=900.)[0]):
        assert bass_sweep(signal, c, 3000, rate, p) is None
    x[t+5:] = 0.
    assert bass_sweep(x, c, 3000, rate, p) is None


def test_no_fabricated_marker_or_replacement_within_tolerance():
    raw, c, t, p = low_note(48000, shift=.016)
    for guide, prior in ((c, None), (c, t), (c, t+12), (c, t-12), (100, p)):
        assert bass_sweep(raw, guide, 3000, 48000, prior) is None


def test_witness_and_body_are_part_of_the_evidence():
    x, c, t, p = low_note(48000)
    saved = bass_sweep(x, c, 3000, 48000, p)
    assert valid_sweep(saved)
    for action in ("drop", "change", "phase", "energy", "witness"):
        bad = deepcopy(saved)
        if action == "drop":
            bad["views"].pop()
        elif action == "change":
            bad["views"][1]["order"] = bad["views"][0]["order"]
        elif action == "phase":
            bad["views"][0]["length"] += 70
        elif action == "energy":
            bad["body"][1]["growth"] = 1.
        elif action == "witness":
            bad["witness"].append(dict(order=bad["witness_order"], frame=t-40, length=40))
        assert not valid_sweep(bad)
