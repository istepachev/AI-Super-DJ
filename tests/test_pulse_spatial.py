"""Known timing and negative controls for hypotheses from the mixture."""
import numpy as np
import pytest

from superdj.pulse_spatial import compare_fronts, source_fronts
from superdj.pulse_spectral import _carrier


def _scene(rate, meter, *, active=True, motion=False):
    rng = np.random.default_rng(35369)
    spacing = .10 + (np.linspace(0, .027, meter*4) if motion else np.zeros(meter*4))
    g = np.rint(rate*(.14+np.cumsum(spacing))).astype(int)
    t = np.arange(g[-1]+round(.18*rate))/rate
    x = .025*np.sin(2*np.pi*91*t) + .019*np.sin(2*np.pi*362*t) + .008*np.sin(2*np.pi*1114*t)
    stereo = x[:, None]*[1., .55]+rng.normal(0., .0006, (len(t), 2))
    hits = []
    for i, guide in enumerate(g):
        if not active or i in (0, 5, 10):
            hits.append(None)
            continue
        at = int(guide)+round(rate*(.023 if i%2 else -.017))
        hits.append(at)
        u = np.arange(round(.059*rate))/rate
        if i%4 == 0:
            s = np.sin(2*np.pi*(178*u-700*u*u)+.21)
        elif i%4 == 1:
            s = rng.normal(0., .42, len(u))
        elif i%4 == 2:
            s = np.sin(2*np.pi*799*u+.48)
        else:
            s = np.sin(2*np.pi*3800*u+.14)
        s *= .19*np.exp(-u/.014)*np.minimum(1., (u+1/rate)/.00055)*np.clip((.059-u)/.004, 0., 1.)
        stereo[at:at+len(u)] += s[:, None]*[.85, (-1.)**i]
    return stereo.astype("float32"), g, hits


@pytest.mark.parametrize("rate,meter", [(44100,3), (48000,4), (96000,3)])
def test_original_channel_timing_does_not_snap(rate, meter):
    x, g, expected = _scene(rate, meter, motion=True)
    backup = x.copy()
    for delta in [0, round(.003875*rate)]:
        rows = source_fronts(x, g+delta, rate)
        assert [r["guide"] for r in rows] == list(g+delta)
        for i, (hit, target) in enumerate(zip(rows, expected)):
            assert hit["slot"] == i and "event" not in hit
            if target is None:
                assert hit["frame"] is None
            else:
                assert hit["frame"] is not None
                assert abs(hit["frame"]-target)*1.e6 <= rate*250
                assert abs(hit["offset_us"]) > 12000
    np.testing.assert_array_equal(x, backup)


def test_no_events_on_stationary_texture_and_incomplete_context():
    x, g, _ = _scene(48000, 3, active=False)
    for signal in [x, np.zeros_like(x), np.repeat(x[:, :1], 2, axis=1)]:
        assert all(r["frame"] is None for r in source_fronts(signal, g, 48000))
    g[[0, -1]] = 0, len(x)-1
    rows = source_fronts(x, g, 48000)
    assert rows[0]["reason"] == rows[-1]["reason"] == "insufficient_context"
    mask = np.zeros(len(g), dtype=bool)
    assert all(r["reason"] == "unmeasured" for r in source_fronts(x, g, 48000, mask=mask))
    with pytest.raises(ValueError):
        source_fronts(x, g, 48000, mask=mask[:-1])


def test_gradient_matches_numerical_difference_on_ramp_and_body():
    p = np.array([.81, .3, .81, .59, .092, .053, -.283, 1.073])
    times = np.arange(-5., 12., 1./48)
    jac = _carrier(times, p, 1., True)
    shifts = np.eye(len(p))*1.e-6
    numerical = np.stack([(_carrier(times, p+d, 1., False)-_carrier(times, p-d, 1., False))/2.e-6
                          for d in shifts], axis=1)
    np.testing.assert_allclose(jac, numerical, atol=1.e-7, rtol=1.e-6)


def test_stereo_candidates_never_replace_drum_or_fill_the_grid():
    origin = 64000
    proposal = [dict(slot=i, guide=t, frame=t+v if v is not None else None, reason="step")
                for i, (t, v) in enumerate(zip(range(6000, 36000, 3600),
                                              (12, -13, -145, 0, None, None, 144, -12)))]
    hits = [dict(slot=r["slot"], guide=r["guide"]+origin,
                 frame=None if r["slot"] in (3, 5) else r["guide"]+origin)
            for r in proposal]
    original = [dict(r) for r in hits]
    result = compare_fronts(proposal, hits, origin, 48000)
    assert hits == original
    assert [r["status"] for r in result["cells"]] == [
        "agrees", "nearby", "competing", "source_only",
        "drums_only", "neither", "nearby", "agrees"]
    assert result["cells"][3]["drum_frame"] is None
    assert result["cells"][1]["delta_us"] < 0
    with pytest.raises(ValueError):
        compare_fronts(proposal, hits, origin+1, 48000)
    proposal[0]["frame"] += 1800
    with pytest.raises(ValueError):
        compare_fronts(proposal, hits, origin, 48000)
