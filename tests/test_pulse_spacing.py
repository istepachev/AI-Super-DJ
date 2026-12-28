import numpy as np
import pytest

from superdj.pulse_spacing import repeated_spacing, _lags


def fixture(meter=4, rate=16000, drift=3, amount=9, phase=0, jump=None):
    rng = np.random.default_rng(202612)
    n = meter*amount
    times = (rate//2)*np.arange(1, n+1)
    source = rng.normal(0, .0003, (times[-1]+rate, 2)).astype(np.float32)
    width = round(.04*rate)
    sounds = rng.normal(0, .025, (meter, 2*width, 2))
    for j, g in enumerate(times):
        centre = int(g)+j*drift+phase+(jump or {}).get(j//meter, 0)
        source[centre-width:centre+width] += sounds[j % meter]
    return source, times


@pytest.mark.parametrize("rate,meter,shift", [(16000, 3, 5), (44100, 4, -6), (48000, 4, 8)])
def test_direction_and_spacing_in_original_samples(rate, meter, shift):
    x, g = fixture(meter, rate, shift, phase=rate//100)
    z = repeated_spacing(x, g, rate, beats_per_bar=meter)
    assert z["advisory_only"] and z["examined"] == len(z["links"]) > 0
    assert z["summary"]["review_tempo"] and z["summary"]["max_prediction_us"] == 0
    assert z["summary"]["period_changes"] == [shift, shift]
    assert all(t["lags"] == [(t["second"]-t["first"])*shift]*4 for t in z["links"])


def test_lag_and_margin_match_direct_normalization():
    x = np.random.default_rng(48).normal(size=(3, 130, 2))
    y = np.random.default_rng(1405).normal(size=x.shape)
    forward = _lags(x, y, 35, 29, 16000)
    for i, (q, r) in enumerate(zip(x, y)):
        kernel = q[30:100]
        corr = np.array([np.sum(kernel*r[j:j+70])/np.linalg.norm(kernel)/np.linalg.norm(r[j:j+70])
                         for j in range(1, 60)])
        idx = corr.argmax()
        assert int(forward[i, 0]) == idx-29
        assert np.isclose(forward[i, 1], corr[idx])
        assert np.isclose(forward[i, 2],
                          corr[idx]-max(corr[np.abs(np.arange(len(corr))-idx) > 16]))


def test_stable_and_stepped_clocks():
    for step, expected in ((None, "no_confirmed_drift"), ({3: 50}, "inconsistent")):
        x, g = fixture(drift=0, jump=step)
        s = repeated_spacing(x, g, 16000, beats_per_bar=4)["summary"]
        assert s["status"] == expected and not s["review_tempo"]


def test_quiet_short_and_cropped_source():
    x, g = fixture()
    z = repeated_spacing(x*0, g, 16000, beats_per_bar=4)
    assert not z["links"] and not z["summary"]["review_tempo"]
    z = repeated_spacing(x, g[:1], 16000, beats_per_bar=4)
    assert z["examined"] == 0 and z["summary"]["status"] == "few_bars"
    z = repeated_spacing(x[g[0]:g[-1]+1], g-g[0], 16000, beats_per_bar=4)
    assert not any(t["first"] == 0 or t["second"] == len(g)-1 for t in z["links"])


def test_invalid_audio_and_times():
    x, g = fixture()
    for args in ((x, g, 16000, True), (x, g, 1., 3), (x[:, 0], g, 16000, 4),
                 (x, [True], 16000, 4), (x, g.astype(float), 16000, 4),
                 (x, g[::-1].astype(np.uint32), 16000, 4),
                 (x, [len(x)], 16000, 4), (x, [-1], 16000, 4)):
        with pytest.raises(ValueError):
            repeated_spacing(*args[:3], beats_per_bar=args[3])
    x[9, 0] = np.nan
    with pytest.raises(ValueError):
        repeated_spacing(x, g, 16000, beats_per_bar=4)


def test_return_template_tracks_exact_opposite_slips_near_a_loud_edge():
    rate = 16000
    rng = np.random.default_rng(411)
    source = rng.normal(0., .0001, size=(3*rate, 2))
    t = np.arange(6)*rate//2+rate//4
    pulse = rng.normal(0., .02, (800, 2))
    neighbour = rng.normal(0., .09, (210, 2))
    for delta in (-272, -8, 0, 8, 272):
        work = source.copy()
        p, q = t[0], t[4]+delta
        work[p-400:p+400] += pulse
        work[q-400:q+400] += pulse
        # The loud neighbour is always beyond the +110 ms edge relative
        # to the matching sound. Only a fixed reverse crop can include it.
        work[q+1770:q+1980] += neighbour
        result = repeated_spacing(work, t, rate, beats_per_bar=4)
        match, = result["links"]
        assert match["lags"] == [delta]*4
