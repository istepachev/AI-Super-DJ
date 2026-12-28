from copy import deepcopy

import numpy as np
import pytest

from superdj.pulse_stability import phase_probe
from superdj.review_events import analyze_percussion


def rows(guides, positions):
    result = []
    for i, (guide, value) in enumerate(zip(guides, positions)):
        e = None if value is None else dict(offset=int(value-guide))
        result.append(dict(slot=i, guide=int(guide), frame=value, event=e))
    return result


def test_span_boundary_missing_clip_and_displaced_event(monkeypatch):
    rate = 48000
    x = np.zeros((rate*2, 2), np.float32)
    q = np.arange(1, 13)*6000
    base = q.tolist()
    base[3:5] = [None, None]
    base[5] += 2800
    orig = rows(q, base)
    orig[6]['clipped'] = True
    frozen = deepcopy(orig)
    calls = []

    def run(src, layer, guides, freq, *, beats_per_bar):
        delta = int(guides[0]-q[0])
        calls.append(delta)
        assert src is x and freq == rate and beats_per_bar == 3
        positions = q.tolist()
        positions[0] += 6 if delta > 0 else -6
        positions[1] += 6 if delta > 0 else -7
        if delta < 0:
            positions[2] = None
        positions[3] = None
        return rows(guides, positions)

    monkeypatch.setattr('superdj.review_events.analyze_percussion', run)
    report = phase_probe(x, x.copy(), q, rate, orig, beats_per_bar=3)
    assert calls == [-498, 498] and orig == frozen
    assert report["observed"] == 9
    assert [c["status"] for c in report["cells"][:7]] == [
        'stable', 'disagreement', 'intermittent', 'unconfirmed',
        'probe_only', 'edge_of_cell', 'probe_only']
    assert report["counts"]["stable"] == [2, 1, 1, 2]
    assert report["cells"][0]["span_us"] == 250
    assert report["cells"][1]["span_samples"] == 13


@pytest.mark.parametrize("rate,meter", [(44100, 3), (48000, 4)])
def test_known_digital_onsets_must_not_track_centre(rate, meter):
    x = np.zeros((3*rate, 2), np.float32)
    q = rate//4 + np.arange(4*meter)*(rate//8)
    exact = []
    for i, t in enumerate(q):
        onset = t + 23*(i-6)
        if i == 5:
            exact.append(None)
            continue
        exact.append(onset)
        k = np.arange(rate//25)
        x[onset:onset+len(k)] = (.5*np.cos(k*420*6.283185/rate)*np.exp(-120*k/rate))[:, None]
    y = .93*x
    result = analyze_percussion(x, y, q, rate, beats_per_bar=meter)
    probe = phase_probe(x, y, q, rate, result, beats_per_bar=meter)
    assert probe["observed"] == len(q)-1
    for cell, target in zip(probe["cells"], exact):
        assert cell["status"] == ("stable" if target is not None else "unconfirmed")
        assert cell["earlier"] == cell["original"] == cell["later"] == target


def test_margin_never_pads_or_borrows_evidence():
    x = np.zeros((48000, 2), np.float32)
    guides = np.arange(4)*6000
    evidence = rows(guides, [None]*4)
    result = phase_probe(x, x, guides, 48000, evidence)
    assert result["status"] == "insufficient_margin" and not result["cells"]
    for invalid in ([dict(evidence[0], frame=0)] + evidence[1:],
                    [dict(evidence[0], guide=1)] + evidence[1:],
                    rows(guides, [3000, None, None, None]), evidence[:-1]):
        with pytest.raises(ValueError):
            phase_probe(x, x, guides, 48000, invalid)
    with pytest.raises(ValueError):
        phase_probe(x, x[:-1], guides, 48000, evidence)
