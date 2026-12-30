"""An existing edge and a proposed adjustment must be evaluated separately."""

import numpy as np
import pytest

from superdj.attack_arbitration import conflict


@pytest.mark.parametrize("rate", [32000, 44100, 48000, 96000])
def test_broadband_overlap_uses_every_trial_and_inclusive_boundary(rate):
    prior = 300
    edge = rate//2000
    proposal = dict(method="sustained_broadband", frame=prior+edge+3,
                    trials=[prior+edge+3, prior+edge])
    assert conflict(None, rate, prior, "original_stereo", proposal) == dict(
        prior=prior, proposed=prior+edge+3, method="sustained_broadband",
        reason="overlapping_uncertainty")
    proposal["trials"][-1] += 1
    assert conflict(None, rate, prior, "original_stereo", proposal) is None
    proposal["trials"] = [prior-edge]
    assert conflict(None, rate, prior, "joint_stereo", proposal)
    for reason in ("local_prediction", "low_drum_energy", None):
        assert conflict(None, rate, prior, reason, proposal) is None
    assert conflict(None, rate, None, "original_stereo", proposal) is None


@pytest.mark.parametrize("rate", [32000, 44100, 48000, 96000])
def test_slope_before_stereo_requires_a_real_change_on_both_orders(rate):
    t = rate//100
    a = np.zeros((t*2, 2), dtype=np.float32)
    a[t+13:, 0] = .125
    proposed = dict(method="bass_slope", frame=t)
    reason = "projected_stereo"
    check = conflict(a, rate, t+13, reason, proposed)
    assert check["reason"] == "weak_early_slope"
    assert check["contrasts"] == [0., 0.]
    assert conflict(a, rate, t-13, reason, proposed) is None
    a[t, 1] = -.01
    assert conflict(a, rate, t+13, reason, proposed) is None
    assert conflict(a[:, ::-1], rate, t+13, reason, proposed) is None
    assert conflict(a, rate, t+13, reason, dict(proposed, frame=3))["contrasts"] == []
    assert conflict(a, rate, t+13, reason, dict(proposed, method="tonal_rise")) is None
