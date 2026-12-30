"""Only impossibility is audible ahead of time. Never certify a forecast."""
from copy import deepcopy
from fractions import Fraction

import numpy as np
import pytest

from superdj.attack_preflight import frame_range, paired_capacity
from superdj.kick_grid import validate_overlap_attacks
from superdj.transition_quality import TransitionFailure


def _case(offsets, tail, *, beats=16, rate=48000, start=900.):
    def point(i, offset):
        grid = start+i/2
        return dict(role="tail", beat=i, observed_seconds=grid+offset/rate, grid_output_seconds=grid)

    measured = [point(i, lag) for i, lags in tail.items() for lag in lags]
    previous = dict(id="left", warp=dict(post_render_transient_audit=dict(final=dict(measured=measured))))
    edge = {"from": "left", "to": "right", "tempo_technique": "shared_phase_sync", "beats": beats}
    rows = [(i, i*rate//2+lag, i/2) for i, lag in offsets.items()]
    projection = dict(rate=rate, frames=beats*rate//2, points=rows)
    incoming = dict(branch="isolated_peaks", beats=beats, projection=projection,
                    unknown_beats=sorted(set(range(1, beats))-set(offsets)))
    return previous, edge, incoming


@pytest.mark.parametrize("rate", [44100, 48000, 96000, 192000])
@pytest.mark.parametrize("sparse", [True, False])
def test_sample_limits_match_direct_enumeration_at_fractional_targets(rate, sparse):
    rng = np.random.default_rng(42)
    # Force boundary and non-integer caps. Check the exact same subtraction as
    # in the final peak audit, including scale-dependent roundoff.
    limit = .0015 if sparse else .003
    for _ in range(40):
        tick = int(rng.integers(rate, rate*420))
        grid = tick/rate
        target = tick+Fraction(int(rng.integers(-rate*3, rate*3)), 500)
        opposite = [float(t) for t in rng.uniform(-.003, .003, 2)]
        if rng.random() < .25:
            opposite = []
        bounds = frame_range(target, grid, rate, rate*430, opposite=opposite, sparse=sparse)
        candidates = np.arange(tick-round(rate*.003)-2, tick+round(rate*.003)+3)
        errors = candidates/rate-grid
        mask = np.abs(errors) <= limit+8*np.finfo(float).eps*430
        for a in opposite:
            mask &= np.abs(a-errors) <= .003+8*np.finfo(float).eps*430
        # The projection can be fractional. Filter the narrow result using
        # exact fractions, avoiding a rounded tick as the expected sample.
        allowed = [int(f) for f in candidates[mask] if abs(float((int(f)-target)/rate)) <= .003]
        assert bounds == ((min(allowed), max(allowed)) if allowed else None)


def test_one_missing_integer_sample_and_nonfinite_target():
    rate = 44100
    assert 264.5/rate < .006
    # 132.2..132.3 samples past the grid contains no integer sample.
    assert frame_range(rate+264.5, 1., rate, rate*2) is None
    assert frame_range(rate+264.3, 1., rate, rate*2) == (rate+132, rate+132)
    with pytest.raises(ValueError):
        frame_range(np.nan, 1., rate, rate*2)


@pytest.mark.parametrize("sign", [-1, 1])
def test_opposing_views_and_one_sample_conflict(sign):
    times = {i: sign*288 for i in range(1, 9)}
    earlier = {i: [sign*144, 0] for i in times}
    a, edge, forecast = _case(times, earlier)
    measurements = a["warp"]["post_render_transient_audit"]["final"]["measured"]
    measurements.append(dict(role="tail", beat=1, witness_only=True, view="unrelated"))
    original = deepcopy((a, edge, forecast))
    evidence = paired_capacity(a, edge, forecast)
    assert evidence["dense"]["possible"] and not evidence["sparse"]["possible"]
    assert not evidence["output_measured"] and (a, edge, forecast) == original
    points = [dict(role="head", beat=i, observed_seconds=i/2+sign*.003,
                   grid_output_seconds=i/2) for i in times]
    b = dict(id="right", warp=dict(post_render_transient_audit=dict(final=dict(measured=points))))
    validate_overlap_attacks([a, b], [deepcopy(edge)])
    # Every individual view still satisfies its own clock. The other view,
    # even with smaller absolute error, rules out the last possible sample.
    measurements[1]["observed_seconds"] -= sign/48000
    with pytest.raises(TransitionFailure) as failure:
        paired_capacity(a, edge, forecast)
    assert failure.value.evidence["dense"]["excluded"] == [1]
    with pytest.raises(ValueError):
        validate_overlap_attacks([a, b], [deepcopy(edge)])


@pytest.mark.parametrize("sign", [-1, 1])
def test_sparse_needs_an_individual_solution_on_both_decks(sign):
    a, edge, forecast = _case({i: sign*216 for i in range(8, 16)},
                              {i: [-sign*72] for i in range(1, 9)})
    evidence = paired_capacity(a, edge, forecast)
    assert not evidence["dense"]["possible"] and evidence["sparse"]["possible"]
    assert evidence["sparse"]["possible_common"] == [8]
    # At exactly 4.5ms target offset the remaining sample can still pass.
    # A non-shared ninth beat can kill sparse coverage too.
    i, t, grid = forecast["projection"]["points"][1]
    forecast["projection"]["points"][1] = (i, t+sign, grid)
    with pytest.raises(TransitionFailure) as failure:
        paired_capacity(a, edge, forecast)
    assert failure.value.evidence["sparse"]["excluded"] == [9]


def test_projection_only_for_its_frozen_branch():
    a, edge, forecast = _case({1: 288}, {1: [-144]})
    assert paired_capacity(a, edge, {}) is None
    assert paired_capacity(a, edge, dict(forecast, branch="template")) is None
    assert paired_capacity(a, dict(edge, tempo_technique="free"), forecast) is None
    assert paired_capacity({"id": "left"}, edge, forecast) is None
    with pytest.raises(ValueError, match="Incomplete"):
        paired_capacity(a, edge, dict(forecast, unknown_beats=[]))
