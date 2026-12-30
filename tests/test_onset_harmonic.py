"""Check diagonal energy sums against a direct convolution, then acoustic gates."""
import numpy as np
import pytest

from superdj import onset_harmonic as harmonic
from superdj import onset_inspection, onset_profile


@pytest.mark.parametrize("order", [0, 1, 2, 4, 7])
def test_all_ramp_costs_match_explicit_filtered_waveforms(order):
    rng = np.random.default_rng(order+7)
    n = 52
    wave = rng.normal(size=(n, 2))
    kernel = rng.normal(size=(order+1, 2, 2))
    data = rng.normal(size=(n, 2))
    grid = onset_profile._profile(data, kernel, wave, 0, 34, 19)
    sampled = onset_profile._profile(data, kernel, wave, 0, 34, 19, hop=3)
    np.testing.assert_array_equal(sampled, grid[::3])
    for q in range(grid.shape[1]):
        for length in range(1, len(grid)+1):
            values = wave*np.clip((np.arange(n)+1-q)/length, 0., 1.)[:, None]
            prediction = np.zeros_like(wave)
            for k in range(order+1):
                prediction[k:] += values[:n-k]@kernel[order-k]
            loss = np.sum((data-prediction)**2)-np.sum(data**2)
            assert grid[length-1, q] == pytest.approx(loss, abs=1.e-8, rel=1.e-9)


@pytest.mark.parametrize("bounds", [(-1, 10, 3), (0, 9, 3), (6, 6, 1), (0, 7, 0)])
def test_bad_ramp_range(bounds):
    data = np.ones((10, 2))
    with pytest.raises(ValueError, match="range"):
        onset_profile._profile(data, np.eye(2)[None], data, *bounds)


def click(rate, *, rise=.00138, shift=0, hz=870., release=.014, seed=773):
    """Use a measured first nonzero frame, independent of the guide."""
    t = round(.14*rate)+shift
    width = round(.12*rate)
    pcm = np.random.default_rng(seed).normal(0., .006, (round(.28*rate), 2))
    axis = np.arange(len(pcm)-t)/rate
    env = .26*np.exp(-axis/release)*np.minimum(1., (axis+1./rate)/rise)
    pcm[t:] += (env*np.sin(2*np.pi*hz*axis+.35))[:, None]*(.85, -.6)
    return pcm.astype("float32"), t, width


@pytest.mark.parametrize("rate", [32000, 44100, 48000, 88200, 96000])
@pytest.mark.parametrize("duration", [.000023, .00138, .00235])
def test_independent_origins_on_both_channels(rate, duration):
    a, t, w = click(rate, rise=duration)
    copy = a.copy()
    hit = harmonic.harmonic_contact(a, t-round(.0079*rate), w, None, rate)
    assert hit["advisory_only"] and hit["method"] == "harmonic"
    assert [v["order"] for v in hit["views"]] == [1, 2, 4, 6]
    assert len(hit["trials"]) == 8
    assert max(abs(u-t) for u in hit["trials"]) <= 2
    assert abs(hit["frame"]-t) <= 1
    np.testing.assert_array_equal(a, copy)


@pytest.mark.parametrize("shift", [-816, -24, 0, 24, 816])
def test_moving_audio_moves_answer_at_fixed_guide(shift):
    x, t, w = click(48000, shift=shift)
    hit = harmonic.harmonic_contact(x, t-shift, w, t+501, 48000)
    assert abs(hit["frame"]-t) <= 2
    assert harmonic.harmonic_contact(x, t-shift, w, t, 48000) is None


@pytest.mark.parametrize("bad", [None, .1, -1, 0, "44100", True, 96001])
def test_broken_endpoint_or_clock(bad):
    x, g, w = click(48000)
    assert harmonic.harmonic_contact(x, g, w, None, bad) is None
    assert harmonic.harmonic_contact(x, bad, w, None, 48000) is None
    assert harmonic.harmonic_contact(x, g, bad, None, 48000) is None


def test_reject_silence_clipping_sustain_and_competition():
    x, g, w = click(48000)
    y = np.roll(x, 1700, axis=0)
    sustained, _, _ = click(48000, release=8.)
    for a in (np.zeros_like(x), x+y, x*12., sustained, x[:, 0], x.astype(int), None):
        assert harmonic.harmonic_contact(a, g, w, None, 48000) is None
    assert harmonic.harmonic_contact(x, g, w, g+w//2, 48000) is None
    assert harmonic.harmonic_contact(x, g, w, None, 100000) is None
    for v in (np.inf, np.nan, 1., -1.):
        x[g+10, 1] = v
        assert harmonic.harmonic_contact(x, g, w, None, 48000) is None


def test_end_to_end_listening_still_requires_three_full_searches(monkeypatch):
    x, g, w = click(48000)
    for name in ("corner_contact", "noise_start", "spatial_sweep", "noise_edge",
                 "isolated_step", "bass_step", "burst_jump", "decay_contact"):
        monkeypatch.setattr(onset_inspection, name, lambda *args, **kw: None)
    contact = onset_inspection.recheck_contact(x, g, w, None, 48000)
    assert contact["method"] == "harmonic" and contact["shifts"] == [-24, 24]
    assert len(contact["trials"]) == 24 and abs(contact["frame"]-g) <= 2
    monkeypatch.setattr(onset_inspection, "harmonic_contact",
                        lambda a, t, *args: harmonic.harmonic_contact(a, t, *args) if t <= g else None)
    assert onset_inspection.recheck_contact(x, g, w, None, 48000) is None


@pytest.mark.parametrize("offset", [-1935, -1375, -900, 550, 940, 1700, 2656])
def test_second_onset_is_not_hidden_by_frequency_suppression(offset):
    x, g, w = click(48000)
    y = x+np.roll(x, offset, axis=0)
    assert harmonic._repeated(y, g, (w-1)//2, g, 870., 48000)
    assert harmonic.harmonic_contact(y, g, w, None, 48000) is None

@pytest.mark.parametrize("rate", [32000, 44100, 48000, 88200, 96000])
def test_long_stereo_predictors_preserve_the_integer_edge(rate):
    x, centre, width = click(rate, rise=.000025)
    original = x.copy()
    hit = harmonic.resonance_contact(x, centre, width, None, rate)
    assert hit["method"] == "resonance" and hit["advisory_only"]
    assert hit["frame"] == centre
    assert [v["order"] for v in hit["views"]] == [7, 11, 16, 24]
    assert all(v["sharp"] >= 4 for v in hit["views"])
    assert max(hit["trials"])-min(hit["trials"]) <= 1
    np.testing.assert_array_equal(x, original)


@pytest.mark.parametrize("shift", [-816, -24, 24, 816])
def test_long_predictors_still_need_the_audio_to_move(shift):
    x, frame, width = click(48000, rise=.000025, shift=shift)
    contact = harmonic.resonance_contact
    assert contact(x, frame-shift, width, None, 48000)["frame"] == frame
    assert contact(x, frame-shift, width, frame, 48000) is None
    assert contact(x+np.roll(x, 970, axis=0), frame-shift, width, None, 48000) is None


@pytest.mark.parametrize("kind", ["early", "late", "ramp", "sharp", "outside", "rate"])
def test_one_disagreement_disqualifies_long_predictors(kind, monkeypatch):
    x, t, w = click(48000, rise=.000025)

    def simulate(*args, order, **opts):
        v = dict(frame=t, initial=t, rise=19, hz=870., decay=.08, quality=.4,
                 fit=.26, coherence=.96, sharp=6.)
        if order == 24:
            v.update({"early": dict(initial=t-2), "late": dict(frame=t+2),
                      "ramp": dict(rise=26), "sharp": dict(sharp=3.99),
                      "outside": dict(frame=t+w//2), "rate": dict(hz=885.)}[kind])
        return v

    monkeypatch.setattr(onset_profile, "fit", simulate)
    assert harmonic.resonance_contact(x, t, w, None, 48000) is None


@pytest.mark.parametrize("time,length,ok", [(0, 6, True), (2, 0, False), (0, 7, False)])
def test_all_shifted_placements_must_match_each_other(time, length, ok, monkeypatch):
    def group(x, g, w, p, rate):
        is_left = g < 6000
        frame = 6200+(time if is_left else 0)
        return [dict(method="resonance", frame=frame, trials=[frame]*8,
                     views=[dict(rise=100+(length if is_left else 0))]*4)]

    monkeypatch.setattr(onset_inspection, "_observe", group)
    v = onset_inspection.recheck_contact(None, 6000, 5800, None, 48000)
    assert (v is not None) == ok
