"""Timing checks on known samples independent of the fit guides."""
import copy

import numpy as np
import pytest

from superdj import pulse_native_edge
from superdj.pulse_delay import local_delay, aligned
from superdj.pulse_partial import partial_onset
from superdj.pulse_reconcile import merge_observations


@pytest.mark.parametrize("rate", [16000, 44100, 48000, 96000])
def test_broadband_breaks_one_period_alias(rate):
    # A two-cycle offset can appear phase-aligned on the strongest carrier.
    rng = np.random.default_rng(11690+rate)
    t = round(.15*rate)
    n = round(.32*rate)
    x = rng.normal(0., .00036, (n, 2))
    y = rng.normal(0., .000015, x.shape)
    p = np.arange(round(.054*rate))/rate
    period = round(rate*.00032)
    wave = .22*np.sin(2*np.pi*rate*p/period+.91)*np.exp(-p/.022)
    wave += .004*rng.normal(size=len(p))*np.exp(-p/.02)
    burst = wave[:, None]*[1., -.81]
    x[t:t+len(p)] += burst
    y[t:t+len(p)] += burst*.03
    pristine = x.copy(), y.copy()
    for shift in (0, period, -period, 2*period, -2*period,
                  round(.017*rate), -round(.017*rate)):
        layer = np.roll(y, shift, axis=0)
        proof = local_delay(x, layer, t, rate)
        assert proof and proof["lag"] == shift
        evidence = {}
        assert aligned(x, layer, t, rate, evidence, require=True) is (shift == 0)
        assert bool(evidence) == (shift == 0)
    assert np.array_equal(x, pristine[0])
    assert np.array_equal(y, pristine[1])
    candidate = partial_onset(x, y, t, rate)
    assert candidate and len(candidate["matches"]) == 2
    for mute in (np.zeros_like(x), np.full_like(x, 1.e-10)):
        assert not local_delay(x, mute, t, rate)
        assert not partial_onset(x, mute, t, rate)
        assert not aligned(x, mute, t, rate, {}, require=True)
    for position in (0, 5, n-2, n):
        assert local_delay(x, y, position, rate) is None
        assert partial_onset(x, y, position, rate) is None
    # A stationary common tone does not establish a new event.
    carrier = np.sin(np.arange(n)*2*np.pi/period)[:, None]*[.27, .14]
    assert not partial_onset(carrier, carrier*.03, t, rate)


def test_displaced_guides_must_confirm_a_peak_on_both_sides(monkeypatch):
    x = np.empty((4000, 2))
    addresses = np.array([202, 1203, 2204, 3205])
    def alternate(samples, guides, rate, mask, shift, full):
        assert samples is x and full
        out = {}
        for i in np.flatnonzero(mask):
            delta = 0
            if abs(shift) == 186:
                delta = 18
            if i == 1 and shift < 0:
                delta = 15
            if i == 2 and shift == 109:
                continue
            if i == 3 and shift == 48:
                delta = 120
            out[i] = int(guides[i]+delta)
        return out
    monkeypatch.setattr(pulse_native_edge, "_locate", alternate)
    candidates = {i: int(t) for i, t in enumerate(addresses)}
    checked = pulse_native_edge.consensus_source(x, addresses, 48000, candidates)
    assert list(checked) == [0]
    accepted, attempted = checked[0]
    assert accepted == [202]*7 and len(attempted) == 9
    assert attempted[1:3] == [220, 220]


@pytest.mark.parametrize("flag", ["manual", "locked", "clipped", "close_pair", "chirp_fit"])
def test_source_refinement_cannot_overwrite_locked_ramp(flag):
    row = dict(slot=0, frame=1208, guide=1200, reason="verified_ramp",
               event=dict(method="verified_ramp", crossings=[1, 2], stereo_correlation=.99, offset=8))
    row["event"][flag] = True
    previous = copy.deepcopy(row)
    proposal = dict(slot=0, frame=1222, prior_frame=1208, action="ramp",
                    timing_reference="original", validation={"matches": [1, 2]})
    assert merge_observations([row], [proposal], 48000) == [previous]
    assert row == previous
