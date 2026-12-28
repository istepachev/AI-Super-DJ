import io
import json

import numpy as np
import pytest

from superdj import kick_grid, percussion
from superdj.pulse_blend import coverage_refusal, fixed_delay_refusal


def test_observable_and_ambiguous_frames_never_mix():
    err = coverage_refusal("tail", (100, 1400), [.25, .5, .75], {.25, .75},
                           set(), [{"seconds": .75}], 2, 44100,
                           attempt=0, used_fresh=True)
    assert str(err) == "Combined percussion fronts remain unverified; review the source window"
    d = json.loads(json.dumps(err.evidence, allow_nan=False))
    assert d["observable_frames"] == [11025, 33075]
    assert d["ambiguous_native_frames"] == [22050]
    assert d["verified_frames"] == [33075]
    assert d["missing_observable_frames"] == [11025]
    assert not d["source_failure_ownership_assigned"]


@pytest.mark.parametrize("role, text", [
    ("head:initial_front", "Known native initial fronts"),
    ("tail:bass_body", "Recovered bass attacks"),
])
def test_mandatory_order_and_complete_result(role, text):
    params = (role, [35, 180], [.4, .9], {.4, .9}, {.4})
    error = coverage_refusal(*params, [], 2, 48000, attempt=0, used_fresh=True)
    assert str(error).startswith(text)
    assert error.evidence["missing_required_frames"] == [19200]
    assert error.evidence["missing_observable_frames"] == [19200, 43200]
    verified = [dict(seconds=.4), dict(seconds=.9)]
    assert coverage_refusal(*params, verified, 2, 48000, attempt=0, used_fresh=False) is None


def timing(t, dt, r=.9, eligible=True):
    return dict(time=t+.2+dt, eligible=eligible, template_correlation=r)


@pytest.mark.parametrize("delta, corr, repair, attempt, fixed", [
    (.003, .98, False, 0, False),
    (.0030000002, .98, False, 0, False),
    (-.003000001, .90, False, 0, True),
    (-.005, .899, False, 0, False),
    (.006, .90, True, 0, False),
    (.004, .90, True, 1, True),
    (.006000001, .90, True, 0, True),
])
def test_strict_delay_boundaries(delta, corr, repair, attempt, fixed):
    rows = [timing(.5, delta, corr)]
    assert fixed_delay_refusal(rows, [.5], {.5}, set(), allow_residual=repair, attempt=attempt) is fixed


def test_never_skip_an_earlier_mutable_decision():
    def fixed(rows, required=set()):
        return fixed_delay_refusal(rows, [.3, .7], {.3, .7}, required, allow_residual=False, attempt=0)
    late = timing(.7, .004)
    assert fixed([timing(.3, 0.), late])
    assert not fixed([timing(.3, 0.), late], {.2})
    assert not fixed([timing(.3, .005, .85), late])
    assert not fixed([timing(.3, .002, eligible=False), late])
    assert not fixed([timing(.3, .005), timing(.7, .001, eligible=False)])


def blend(monkeypatch, responses, estimates, *, bass=False, repair=False):
    rate = 16000
    pcm = np.zeros((2*rate, 2), dtype="float32")
    pcm[rate] = 1.
    def templates():
        buf = io.BytesIO()
        np.savez(buf, templates=np.ones((1, 200), dtype=np.float32))
        buf.seek(0)
        return buf
    source = dict(attack_templates_path=templates(),
                  events=[dict(beat=1, output_seconds=1.)])
    if bass:
        source["bass_attack_templates_path"] = templates()
    warp = dict(input_output_beat_mapping=dict(head=[dict(output_seconds=0.)]),
                source_kick_alignment=dict(head=source))
    def read_rows(*args, **kwargs):
        return [responses.pop(0)]
    def estimate(a, b, *args, **kwargs):
        estimates.append(a.copy())
        return dict(drums_out=a, drums_in=b), []
    monkeypatch.setattr(kick_grid, "template_attack_rows", read_rows)
    monkeypatch.setattr(percussion, "final_drum_estimates", estimate)
    gains = dict(bass_in=np.ones((len(pcm), 1)))
    return percussion.verify_blended_fronts(pcm, rate, {}, warp, gains, ".",
                                             allow_pitch_changing_residual=repair)


def test_diagnostic_at_original_rate_and_failed_position(monkeypatch):
    estimates = []
    calls = [timing(1., 0., eligible=False) for _ in range(2)]
    with pytest.raises(ValueError, match="Combined percussion fronts") as error:
        blend(monkeypatch, calls, estimates)
    evidence = error.value.evidence
    assert evidence["sample_rate"] == evidence["missing_observable_frames"][0] == 16000
    assert evidence["role"] == "head" and evidence["used_fresh_estimate"]
    assert evidence["attack_band_hz"] == [100, 1400]
    assert len(estimates) == 1 and not calls


def test_no_repeat_when_strong_contradiction_cannot_be_repaired(monkeypatch):
    estimates = []
    with pytest.raises(ValueError, match="misses the shared clock") as error:
        blend(monkeypatch, [timing(1., -.010916667, .9256)], estimates)
    assert error.value.evidence["fixed_before_fresh_estimate"] and not estimates
    assert error.value.evidence["observed_delay_seconds"] == -.010916667


def test_one_fresh_view_for_two_template_families_of_same_pcm(monkeypatch):
    estimates = []
    calls = [timing(1., 0., eligible=False), timing(1., 0.),
             timing(1., 0., eligible=False), timing(1., 0.)]
    _, report = blend(monkeypatch, calls, estimates, bass=True)
    assert not calls and len(estimates) == 1
    assert [z["role"] for z in report["checks"]] == ["head", "head:bass_body"]
    assert all(z["fresh_percussion_view_used"] for z in report["checks"])


def test_fresh_mixture_is_remeasured_after_permitted_repair(monkeypatch):
    estimates = []
    calls = [timing(1., .004), timing(1., 0.), timing(1., 0., eligible=False), timing(1., 0.)]
    _, report = blend(monkeypatch, calls, estimates, repair=True)
    assert not calls and len(estimates) == 2
    assert not np.array_equal(*estimates)
    assert len(report["local_combined_waveform_refinements"]) == 1
