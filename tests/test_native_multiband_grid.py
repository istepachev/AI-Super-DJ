"""Independent contracts for the physical multiband quarter-clock fallback.

No source metadata in these fixtures is a substitute for an acoustic event. In
particular, the adversarial model provides a very plausible, but jittering,
quarter grid. The independently constructed source is the expected answer.
"""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from superdj import native_onset_grid as grid


SR = 12_000
PERIOD = 60 / 110
N = 192
START = .231
SOURCE = "9" * 64
FALLBACK_METHOD = "independent_multiband_causal_fallback_v1"


def _raw_front(sr=SR):
    t = np.arange(round(.018 * sr), dtype=np.float64) / sr
    # A repeated sharp broadband edge. This waveform is intentionally not a
    # low sinusoid, and retains a separately testable transient in both bands.
    return (
        .56 * np.sin(2 * np.pi * 952 * t) * np.exp(-t * 270)
        + .38 * np.sin(2 * np.pi * 2_190 * t) * np.exp(-t * 380)
    ).astype(np.float32)


def _fixture(kind="constant", *, silent=(), n=N):
    """Independent ground truth, alternating sound families, and separate meter.

    The low body is deliberately late, early, and offbeat, so a detector that
    equates its maximum with a quarter front fails even though physical fronts
    are periodic. Structural changes are real 16-quarter boundaries.
    """
    rng = np.random.default_rng(413)
    ordinals = np.arange(n)
    expected = START + PERIOD * ordinals
    if kind == "variable":
        expected = np.r_[START, START + np.cumsum(PERIOD * (1 + np.linspace(-.082, .082, n - 1)))]
    length = round((expected[-1] + .56) * SR)
    x = np.zeros(length, dtype=np.float32)
    f = _raw_front()
    t = np.arange(round(.082 * SR)) / SR
    body = (.80 * np.sin(2 * np.pi * 71 * t) * np.exp(-t * 29)).astype(np.float32)
    silent = set(silent)
    for i, when in enumerate(expected):
        if i not in silent:
            at = round(when * SR)
            if kind == "offbeat":
                # The only strong raw periodic family is physically half a
                # beat from the model's quarter ordinals; never adopt it.
                at += round(PERIOD / 2 * SR)
            if kind == "heldout_conflict" and (i // 16) % 4 == 3:
                # Entire independent zones disagree with training. The audio
                # still has a loud event near every reported model quarter.
                at += round(.032 * SR)
            if at + len(f) <= length and kind != "no_front":
                x[at:at + len(f)] += f * (1 + .03 * (i % 4))
                if kind == "dual_phase":
                    q = at + round(.048 * SR)
                    if q + len(f) <= length:
                        x[q:q + len(f)] += f * (1 + .03 * (i % 4))
            # Entirely distinct bass texture; independent body times cover
            # the full quarter instead of voting for a single periodic phase.
            lo = round(when * SR) + round(rng.uniform(.005, PERIOD - .005) * SR)
            if lo + len(body) <= length:
                x[lo:lo + len(body)] += body * rng.uniform(.78, 1.15)
        # A low-amplitude musical background gives independent structural/bar
        # context, but no abrupt transient at the reported model beat.
        a = round(when * SR) + round(.095 * SR)
        b = min(length, round((when + PERIOD - .055) * SR))
        if b > a:
            q = np.arange(b - a) / SR
            tone = (260, 380, 510, 640)[(i // 16) % 4]
            env = np.sin(np.pi * np.arange(len(q)) / max(1, len(q) - 1)) ** 2
            phrase_amplitude = (.18, .46, .22, .52)[(i // 16) % 4]
            x[a:b] += (phrase_amplitude * (np.sin(2 * np.pi * tone * q) + .25 * np.sin(2 * np.pi * 2 * tone * q)) * env).astype(np.float32)
    # Independently audible phrase-level sustained harmony, including around
    # the physical fronts (the previous per-quarter bed begins only at +95ms).
    # Soft 50ms boundaries do not become false percussion attacks themselves.
    for i in range(0, n, 16):
        a = max(0, round((expected[i] - .07) * SR))
        b = min(length, round((expected[i + 16] - .07) * SR)) if i + 16 < n else length
        q = np.arange(b - a, dtype=np.float64) / SR
        f = (310, 430, 570, 710)[(i // 16) % 4]
        tone = .25 * (np.sin(2 * np.pi * f * q) + .5 * np.sin(2 * np.pi * 1.5 * f * q))
        ramp = min(round(.05 * SR), len(tone) // 2)
        if ramp:
            fade = np.sin(np.linspace(0, np.pi / 2, ramp)) ** 2
            tone[:ramp] *= fade
            tone[-ramp:] *= fade[::-1]
        x[a:b] += tone.astype(np.float32)
    # Deliberately wrong model, but correct coarse ordinal and downbeat phase.
    noise = np.asarray([.012, -.018, .020, -.007, .005, -.016, .018, -.012])
    model = expected + noise[ordinals % len(noise)]
    return x, expected, model.tolist(), model[::4].tolist()


def _review(kind="constant", *, silent=(), meter=True, n=N):
    audio, expected, beats, downbeats = _fixture(kind, silent=silent, n=n)
    out = grid.review_source(audio, SR, beats, downbeats, 110., source_sha256=SOURCE, model_meter_accepted=meter)
    return out, expected, beats, downbeats


def _nearest_observation(evidence, seconds):
    obs = evidence["observations"]
    return min(obs, key=lambda a: abs(a["grid_sample"] / SR - seconds))


def test_fallback_recovers_actual_fronts_without_low_body_phase_or_neural_jitter():
    audio, _, beats, downbeats = _fixture()
    # This reproduces the specific old failure, rather than only testing a
    # positive result that the old algorithm would already have obtained.
    views = grid._views(audio)
    events, _ = grid._coarse_events(views["low"][1], PERIOD)
    with pytest.raises(grid.UnconfirmedGrid, match="low-body phase"):
        grid._fold(events, PERIOD, len(audio) / SR)
    out = grid.review_source(audio, SR, beats, downbeats, 110., source_sha256=SOURCE)
    assert out["status"] == grid.CONFIRMED, out.get("reason")
    assert out["clock_evidence"]["method"] == FALLBACK_METHOD
    assert abs(out["source_clock_period_seconds"] - PERIOD) < 0.00004
    assert out["coverage"]["heldout_supported_within_3ms"] >= 8
    assert len(out["coverage"]["heldout_supported_zones"]) >= 2
    # Compare independently known physical waveform locations, not the fitted
    # output grid against itself or its own rounded sample coordinates.
    expected = START + PERIOD * np.arange(N)
    measured = [o for o in out["observations"] if o["source_primary_observed"]]
    assert len(measured) >= .65 * N
    error_ms = [1000 * min(abs(o["raw_front_sample"] / SR - t) for t in expected) for o in measured]
    assert max(error_ms) < 3
    model_errors = [1000 * abs(a - b) for a, b in zip(expected, beats)]
    assert np.median(model_errors) > 10
    assert out["binding_sha256"] == grid.evidence_binding(out)


def test_missing_physical_fronts_remain_inferred_and_do_not_create_neural_confidence():
    silent = set(range(48, 64)) | {11, 24, 136}
    # Keep four withheld zones, one physically silent and three remaining.
    out, expected, beats, downs = _review(silent=silent, n=256)
    assert out["status"] == grid.CONFIRMED, out.get("reason")
    assert out["clock_evidence"]["method"] == FALLBACK_METHOD
    for i in silent:
        o = _nearest_observation(out, expected[i])
        assert abs(o["grid_sample"] / SR - expected[i]) < .003
        assert not o["source_primary_observed"]
        assert not o["source_primary_within_3ms"]
    info = {"status": "model_predicted", "human_reviewed": False}
    diagnostics = {"confidence": .82, "meter_consistency": .91}
    b, d, g, diag, evidence = grid.apply_model_review(out, beats, downs, info, diagnostics)
    assert evidence["auto_applied"] and g["human_reviewed"] is False
    assert diag["confidence"] == .82
    assert evidence["original_model_grid"]["beats_seconds"] == beats
    for key in ("neural_beat_probability_by_beat", "neural_downbeat_probability_by_beat"):
        assert key not in g
    record = {"path": "unused.flac", "beats": b, "downbeats": d, "grid_status": "model_predicted", "grid": g,
              "provenance": {"source_sha256": SOURCE}, "native_onset_grid": evidence}
    assert grid.confirmed_record(record) is evidence
    altered = deepcopy(record)
    altered["native_onset_grid"]["observations"][5]["source_primary_observed"] ^= True
    assert grid.confirmed_record(altered) is None


@pytest.mark.parametrize("kind", ["variable", "offbeat", "heldout_conflict", "no_front", "dual_phase"])
def test_unconfirmed_sources_do_not_gain_a_uniform_beat_clock(kind):
    out, _, beats, downs = _review(kind)
    assert out["status"] != grid.CONFIRMED, (kind, out.get("clock_evidence"), out.get("coverage"))
    assert not out.get("auto_applied") and not out.get("corrected_beat_samples")
    original_info = {"status": "model_predicted", "human_reviewed": False}
    original_diagnostics = {"confidence": .87}
    b, d, g, diagnostics, review = grid.apply_model_review(out, beats, downs, original_info, original_diagnostics)
    assert (b, d, g, diagnostics) == (beats, downs, original_info, original_diagnostics)
    assert not review.get("auto_applied")


def test_multiband_never_invents_meter_when_model_meter_is_not_supported():
    out, _, _, _ = _review(meter=False)
    assert out["status"] != grid.CONFIRMED and not out.get("corrected_beat_samples")


def test_original_successful_low_body_route_not_replaced_by_fallback():
    sr = SR
    n = 144
    start = .21
    p = .5
    audio = np.zeros(round((start + n * p + .2) * sr), dtype=np.float32)
    # A controlled ordinary kick with consistent delayed low body. Keep this
    # source separate from the test that induces low periodicity failure.
    for i in range(n):
        at = round((start + p * i) * sr)
        q = np.arange(80) / sr
        audio[at:at + 80] += (.62 * np.sin(2 * np.pi * 950 * q) * np.exp(-q * 330)).astype(np.float32)
        lo = at + round(.017 * sr)
        q = np.arange(1000) / sr
        audio[lo:lo + 1000] += (.8 * np.sin(2 * np.pi * 75 * q) * np.exp(-q * 37)).astype(np.float32)
        body = at + round(.10 * sr)
        q = np.arange(round(.34 * sr)) / sr
        f = (150, 225, 330, 440)[(i // 16) % 4]
        audio[body:body + len(q)] += (.08 * np.sin(2 * np.pi * f * q)).astype(np.float32)
    beats = [start + i * p + .020 for i in range(n)]
    out = grid.review_source(audio, sr, beats, beats[::4], 120., source_sha256=SOURCE)
    assert out["status"] == grid.CONFIRMED
    assert out["clock_evidence"].get("method") != FALLBACK_METHOD
    assert out["observations"][0]["status"] in {"two_independent_views_causal_primary", "inferred_quarter_or_ambiguous_source_event"}
    assert out["binding_sha256"] == grid.evidence_binding(out)
