"""Known onsets and adversarial controls for the low-sweep profile."""
import numpy as np
import pytest

from superdj import onset_bass_profile as bass
from superdj import onset_low_body as body
from superdj import onset_projection as projected
from superdj import onset_companion as extra


def low_oscillator(rate, offset=0, start=170., final=62., bend=99., attack=.00074,
                   decay=47., amplitude=.24, theta=.4, noise=.008, seed=804):
    rng = np.random.default_rng(seed)
    n = round(.27*rate)
    g = round(.13*rate)
    samples = rng.normal(0., noise, (n, 2))
    t = np.arange(n-g-offset)/rate
    phase = 2*np.pi*(t*final+(start-final)*(1.-np.exp(-bend*t))/bend)
    shape = np.minimum((t+1./rate)/attack, 1.)*np.exp(-decay*t)
    samples[g+offset:] += (amplitude*shape*np.sin(theta+phase))[:, None]*(.91, .73)
    return samples.astype("float32"), g, round(.125*rate)


@pytest.mark.parametrize("rate", [32000, 44100, 48000, 88200, 96000])
@pytest.mark.parametrize("rise", [.00005, .00074, .00152])
def test_sweep_is_not_its_loudest_cycle(rate, rise):
    x, g, w = low_oscillator(rate, offset=-432, attack=rise)
    original = x.copy()
    hit = bass.bass_contact(x, g, w, None, rate)
    assert hit["advisory_only"] and hit["method"] == "sweep_profile"
    assert len(hit["trials"]) == 10
    assert max(abs(t-g+432) for t in hit["trials"]) <= 2
    assert abs(hit["frame"]-g+432) <= 2
    np.testing.assert_array_equal(x, original)


@pytest.mark.parametrize("offset", [-816, -24, 0, 24, 816])
def test_displaced_audio_and_prior_protection(offset):
    x, g, w = low_oscillator(48000, offset=offset)
    hit = bass.bass_contact(x, g, w, g-600, 48000)
    assert abs(hit["frame"]-g-offset)*4000 <= 48000
    assert bass.bass_contact(x, g, w, g+offset, 48000) is None


def test_bad_clocks_missing_or_stable_tone_and_competing_attacks():
    x, g, w = low_oscillator(48000)
    y = np.roll(x, 2112, axis=0)
    z = low_oscillator(48000, start=95., final=95., noise=.0002)[0]
    for signal in (x*8., x[:, 0], np.zeros_like(x), x+y, None, z):
        assert bass.bass_contact(signal, g, w, None, 48000) is None
    for where in (0, len(x)-1, -3, .5, False, None):
        assert bass.bass_contact(x, where, w, None, 48000) is None


def test_rival_scan_and_conflicting_origins_do_not_replace_a_prior(monkeypatch):
    x, g, w = low_oscillator(48000)
    seen = []

    def competing(pcm, center, half, prior, rate, shift):
        seen.append(shift)
        return dict(trials=[center+16*bool(shift)], frame=center)

    monkeypatch.setattr(bass, "_measure", competing)
    assert bass.bass_contact(x, g, w, g-123, 48000) is None
    assert seen == [0, 3]


def test_parameter_filter_matches_explicit_fir_for_all_channels():
    rng = np.random.default_rng(413)
    kernel = rng.normal(size=(5, 2, 2))
    changes = rng.normal(size=(112, 9, 2))
    actual = bass._filter(changes, kernel)
    for k in range(changes.shape[1]):
        wave = changes[:, k, :]
        expected = np.zeros_like(wave)
        for i, stage in enumerate(kernel[::-1]):
            expected[i:] += wave[:len(wave)-i]@stage
        np.testing.assert_allclose(actual[:, k, :], expected, atol=1.e-12)
        np.testing.assert_allclose(bass._filter(wave, kernel), expected, atol=1.e-12)


@pytest.mark.parametrize("rate", [32000, 44100, 48000, 88200, 96000])
@pytest.mark.parametrize("rise", [.00005, .00074, .00152])
def test_filtered_body_has_no_filter_delay(rate, rise):
    x, g, w = low_oscillator(rate, offset=-432, attack=rise)
    original = x.copy()
    hit = body.low_contact(x, g, w, None, rate)
    assert hit["advisory_only"] and hit["method"] == "low_body"
    assert len(hit["trials"]) == 10
    assert {v["order"] for v in hit["views"]} == {7, 12, 18, 24}
    assert max(abs(t-g+432)*4000 for t in hit["trials"]) <= rate
    assert abs(hit["frame"]-g+432) <= 3
    np.testing.assert_array_equal(x, original)


@pytest.mark.parametrize("offset", [-816, -24, 0, 24, 816])
def test_body_displaced_audio_respects_prior(offset):
    x, g, w = low_oscillator(48000, offset=offset)
    hit = body.low_contact(x, g, w, g+1500, 48000)
    assert abs(hit["frame"]-g-offset)*4000 <= 48000
    assert body.low_contact(x, g, w, g+offset, 48000) is None


@pytest.mark.parametrize("seconds", [.00875, .012, .017, .024, .035, .044, .0567])
@pytest.mark.parametrize("seed", [1, 4, 9])
def test_second_bass_attack_hidden_in_the_tail(seconds, seed):
    rate = 48000
    x, g, w = low_oscillator(rate, offset=-1200, seed=seed, amplitude=.19, noise=.005,
                             start=158.+7*seed, final=62., bend=108., attack=.00065,
                             decay=67., theta=seed+.5)
    y = low_oscillator(rate, offset=-1200+round(seconds*rate), seed=seed+20, amplitude=.19,
                       noise=0., start=185., final=67., bend=90., attack=.00065,
                       decay=65., theta=seed+.9)[0]
    assert body.low_contact(x+y, g, w, None, rate) is None


def test_repeated_body_veto_is_applied_independently_on_both_scans(monkeypatch):
    x, g, w = low_oscillator(48000)
    calls = []

    def competing(pcm, guide, half, frame, at, params, rate):
        calls.append(frame)
        return len(calls) == 2

    monkeypatch.setattr(body, "repeated_body", competing)
    assert body.low_contact(x, g, w, g-600, 48000) is None
    assert len(calls) == 2


def test_no_body_mark_on_bad_clocks_clipping_noise_or_continuous_signal():
    x, g, w = low_oscillator(48000)
    z = low_oscillator(48000, start=95., final=95., noise=.0002)[0]
    for signal in (x*8., x[:, 0], np.zeros_like(x), np.full_like(x, np.nan),
                   np.random.default_rng(16).normal(size=x.shape)*.02, None, z):
        assert body.low_contact(signal, g, w, None, 48000) is None
    for where in (0, len(x)-1, -3, .5, False, None):
        assert body.low_contact(x, where, w, None, 48000) is None


@pytest.mark.parametrize("rate", [32000, 44100, 48000, 88200, 96000])
@pytest.mark.parametrize("offset", [-816, -24, 0, 24, 816])
def test_predictive_projection_stays_on_the_native_time_axis(rate, offset):
    x, g, w = low_oscillator(rate, offset=offset)
    before = x.copy()
    hit = projected.predicted_contact(x, g, w, None, rate)
    assert hit["advisory_only"] and hit["method"] == "predicted_bass"
    assert len(hit["trials"]) == 14
    assert max(abs(t-g-offset) for t in hit["trials"]) <= 2
    for scan in (hit, hit["alternative"]):
        assert [v["order"] for v in scan["projections"]] == [1, 4, 12]
        assert [v["order"] for v in scan["views"]] == [7, 12, 18, 24]
    np.testing.assert_array_equal(x, before)


def test_predictor_rejects_bad_signals_and_preserves_a_prior():
    x, g, w = low_oscillator(48000)
    assert projected.predicted_contact(x, g, w, g, 48000) is None
    for values in (x*8., x[:, 0], np.zeros_like(x), np.full_like(x, np.nan),
                   np.random.default_rng(16).normal(size=x.shape)*.02, None, x[::-1]):
        assert projected.predicted_contact(values, g, w, None, 48000) is None
    for values in (x[:, ::-1], -x, x*.5):
        edge = projected.predicted_contact(values, g, w, g+400, 48000)
        assert max(abs(t-g) for t in edge["trials"]) <= 2


def test_disagreement_on_the_second_lattice_is_a_veto(monkeypatch):
    x, g, w = low_oscillator(48000)
    calls = []

    def competing(pcm, guide, half, frame, at, params, rate):
        calls.append(frame)
        return len(calls) == 2

    monkeypatch.setattr(body, "repeated_body", competing)
    assert projected.predicted_contact(x, g, w, g-600, 48000) is None
    assert len(calls) == 2


@pytest.mark.parametrize("mode", ["precision", "support", "nan", "too_late"])
def test_one_bad_projected_fit_is_enough_to_abstain(monkeypatch, mode):
    x, g, w = low_oscillator(48000)
    original = projected._causal_view

    def corrupt(pcm, at, angle, hz, rate, order, pre, tail):
        report, params = original(pcm, at, angle, hz, rate, order, pre, tail)
        if order == 4:
            if mode == "precision":
                report["sensitivity_ms"] = .126
            elif mode == "support":
                report["fraction"] = .349
            elif mode == "nan":
                report["noise"] = float("nan")
            else:
                report["frame"] += 8
        return report, params

    monkeypatch.setattr(projected, "_causal_view", corrupt)
    assert projected.predicted_contact(x, g, w, None, 48000) is None


@pytest.mark.parametrize("rate", [32000, 44100, 48000, 96000])
def test_second_bass_search_never_votes_against_the_established_edge(rate):
    x, g, w = low_oscillator(rate, offset=60)
    hit = extra.candidate(x, g, w, g-600, rate)
    assert hit["advisory_only"] and not hit["playback_changed"]
    assert hit["method"] == "oriented_body"
    assert len(hit["trials"]) == 30 and len(hit["competing"]) == 6
    assert max(abs(t-g-60) for t in hit["trials"]) <= 3
    assert extra.candidate(x, g, w, g+60, rate) is None
    assert extra.candidate(np.zeros_like(x), g, w, None, rate) is None


def test_competing_body_is_never_silently_removed(monkeypatch):
    x, g, w = low_oscillator(48000, offset=-23)
    seen = []

    def competing(pcm, guide, half, frame, at, params, rate):
        seen.append((guide, frame))
        return len(seen) % 2 == 0

    monkeypatch.setattr(body, "repeated_body", competing)
    hit = extra.candidate(x, g, w, g+444, 48000)
    assert hit["competing"] == [False, True]*3
    assert [v[0]-g for v in seen] == [0, 0, -24, -24, 24, 24]
    assert hit["advisory_only"] and not hit["playback_changed"]
