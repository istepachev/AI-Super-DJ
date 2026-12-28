"""An immutable recipe may be refused early, never accepted early."""
from copy import deepcopy

import numpy as np
import pytest

from superdj import difficult_mix as recovery, mixing, percussion
from superdj.transition_quality import TransitionFailure
from test_difficult_mix import setup_rescue


@pytest.mark.parametrize("rate", [8000, 44100, 48000])
def test_report_only_true_sustained_losses_in_native_frames(rate):
    step = rate//2
    a = np.ones((step*32 + 17, 2), dtype="f4")
    b = a.copy()
    mixed = a.copy()
    mixed[:step*3] = 0  # initial excluded region
    mixed[step*4:step*6] = 0  # one second
    assert recovery.audit_impulse(a, b, mixed, rate)["passed"]
    mixed[step*7:step*10] = 0
    mixed[step*13:step*18] = 0
    mixed[step*22:] = 0
    a[step*22:] = b[step*22:] = 0  # quiet in the sources too
    result = recovery.audit_impulse(a, b, mixed, rate)
    assert not result["passed"] and result["sustained_available_energy_loss_seconds"] == 2.5
    assert result["sample_rate"] == rate and result["block_frames"] == step
    assert result["loss_spans_frames"] == [[step*7, step*10], [step*13, step*18]]


def test_bad_fixed_recipe_skips_late_views_and_keeps_original_refusal(monkeypatch, tmp_path):
    sr, a, b, clips, edge, calls, kw = setup_rescue(monkeypatch)
    before = deepcopy(edge)
    monkeypatch.setattr(mixing, "blend", lambda *args, **kwargs: (np.zeros_like(a), {}))
    monkeypatch.setattr(percussion, "verification_components",
                        lambda *args, **kwargs: pytest.fail("Unnecessary component isolation"))
    initial = kw["initial_error"]
    with pytest.raises(TransitionFailure) as err:
        recovery.recover(a, b, sr, clips, edge, tmp_path, **kw)
    assert err.value is initial and edge == before and calls == ["estimates"]
    early = initial.evidence["difficult_transition_recovery"]["early_losses"]
    assert early and all(u["impulse"]["loss_spans_frames"] for u in early)


def test_possible_residual_still_reaches_the_normal_verifier(monkeypatch, tmp_path):
    sr, a, b, clips, edge, calls, kw = setup_rescue(monkeypatch)
    monkeypatch.setattr(mixing, "blend", lambda *args, **kwargs: (np.zeros_like(a), {}))

    def try_repair(*args, **kwargs):
        assert kwargs["allow_pitch_changing_residual"]
        calls.append("residual")
        raise ValueError("No acceptable repair")

    monkeypatch.setattr(percussion, "verify_blended_fronts", try_repair)
    with pytest.raises(TransitionFailure) as err:
        recovery.recover(a, b, sr, clips, edge, tmp_path,
                         allow_pitch_changing_residual=True, **kw)
    assert "residual" in calls and err.value is kw["initial_error"]
    assert "early_losses" not in err.value.evidence["difficult_transition_recovery"]


def test_failed_first_recipe_does_not_skip_the_next_or_its_final_gate(monkeypatch, tmp_path):
    sr, a, b, clips, edge, calls, kw = setup_rescue(monkeypatch)
    original = mixing.blend

    def first_quiet(*args, **kwargs):
        pcm, report = original(*args, **kwargs)
        calls.append("recipe")
        return (np.zeros_like(pcm) if calls.count("recipe") == 1 else pcm), report

    monkeypatch.setattr(mixing, "blend", first_quiet)
    result, candidate = recovery.recover(a, b, sr, clips, edge, tmp_path, **kw)
    assert calls == ["estimates", "recipe", "recipe", "fronts"]
    assert len(result) == len(a) and candidate["quality_gate"]["passed"]
    audit = candidate["difficult_transition_recovery"]
    assert audit["recipes_attempted"] == 2 and audit["impulse"]["passed"]
    assert len(audit["early_losses"]) == 1
    assert audit["early_losses"][0]["recipe"] != audit["recipe"]
