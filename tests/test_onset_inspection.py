"""An alternative still needs full agreement on all three displaced scans."""
import numpy as np
import pytest

from superdj import onset_inspection as ins


def _cell(**values):
    return dict(dict(status="unchanged", first=6000, original=6000), **values)


def _point(at, method="noise_rise"):
    return dict(frame=at, method=method, trials=[at, at+2], advisory_only=True)


@pytest.mark.parametrize("reason", ["protected", "competing", "source_only", "paired_review"])
def test_fixed_decisions_and_conflicts_are_final(reason, monkeypatch):
    def forbidden(*args):
        pytest.fail("No rescan over protected times or vetoes")
    monkeypatch.setattr(ins, "_observe", forbidden)
    cells = [_cell(status=reason), _cell(stereo_veto={"why": "stereo"}),
             _cell(refused_proposal={}), _cell(first=5940)]
    ins.inspect_remaining(None, [6100, 12000, 18500, 24500], cells, 48000)
    assert not any("proposal" in c for c in cells)


def test_same_signed_time_at_all_three_shifts(monkeypatch):
    calls = []

    def observe(source, guide, width, prior, rate):
        calls.append((guide, width, prior))
        return [_point(5985)]

    monkeypatch.setattr(ins, "_observe", observe)
    cells = [_cell(), _cell(status="protected")]
    ins.inspect_remaining(None, np.array([6100, 12400]), cells, 48000)
    assert calls == [(6100, 6300, 6000), (6076, 6300, 6000), (6124, 6300, 6000)]
    assert cells[0]["status"] == "source_only"
    assert cells[0]["original"] == 6000 and cells[0]["first"] == 5985
    assert cells[0]["proposal"]["trials"] == [5985, 5987]*3


@pytest.mark.parametrize("last", [[], [_point(6000)], [_point(5985, "predicted_corner")],
                                  [_point(5985), _point(6030, "tonal_corner")]])
def test_disagreement_or_missing_context_never_replaces_a_mark(last, monkeypatch):
    answers = iter([[_point(5985)], [_point(5985)], last])
    monkeypatch.setattr(ins, "_observe", lambda *args: next(answers))
    assert ins.recheck_contact(None, 6100, 6300, 6000, 48000) is None


def test_displaced_estimate_must_still_belong_to_the_original_slot(monkeypatch):
    monkeypatch.setattr(ins, "_observe", lambda *args: [_point(9000)])
    assert ins.recheck_contact(None, 6100, 5800, None, 48000) is None


def test_empty_position_requires_full_scan_instead_of_switching_between_methods(monkeypatch):
    for name in ("spatial_sweep", "corner_contact", "noise_start", "noise_edge"):
        monkeypatch.setattr(ins, name, lambda *args, **kw: None)

    def local(x, g, *args):
        return None if g < 6000 else _point(5930, "bass_step")

    monkeypatch.setattr(ins, "bass_step", local)
    monkeypatch.setattr(ins, "isolated_step", lambda *args: _point(5930, "isolated_step"))
    mark = ins.recheck_contact(None, 6000, 5000, None, 48000)
    assert mark["method"] == "isolated_step" and mark["frame"] == 5930
    assert len(mark["trials"]) == 10
    assert mark["local"]["method"] == "bass_step"
    monkeypatch.setattr(ins, "bass_step", lambda *args: _point(5945, "bass_step"))
    assert ins.recheck_contact(None, 6000, 5000, None, 48000) is None
    monkeypatch.setattr(ins, "isolated_step", lambda *args: None)
    assert ins.recheck_contact(None, 6000, 5000, None, 48000) is None
