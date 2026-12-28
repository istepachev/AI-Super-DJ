import io
from types import SimpleNamespace

import numpy as np
import pytest

from superdj.pulse_preview import coverage_hint, preview_coverage


def test_two_families_require_priority_but_never_refuse():
    active = range(1,32)
    sparse = range(1,18)
    first = coverage_hint(32, active, sparse, active, sparse)
    assert first["priority"] == "first" and first["body"]["longest"] == 14
    assert first["upper"]["weak"] == [16]
    assert first["advisory_only"] and "passed" not in first
    other = coverage_hint(32, active, sparse, active, active)
    assert other["priority"] == "check"
    assert other["reasons"] == ["body_coverage"]


def test_edge_of_coverage_and_no_bass_are_distinct():
    full = range(1,32)
    edge = coverage_hint(32, full, range(1,24), [], full)
    assert edge["reasons"] == ["body_at_limit"]
    assert coverage_hint(32, full, full, [], full)["priority"] == "normal"
    assert coverage_hint(32, full, full, range(1,16), full)["reasons"] == ["long_low_gap"]
    assert coverage_hint(32, full, full, range(1,17), full)["priority"] == "normal"
    assert coverage_hint(32, [], full, full, full)["priority"] == "unrated"
    assert coverage_hint(12, range(1,12), [], [], [])["priority"] == "unrated"


@pytest.mark.parametrize("bad", [[-1], [True], [0], [1,1], [16], [1.0]])
def test_indices_are_interior_once(bad):
    with pytest.raises(ValueError):
        coverage_hint(16, range(1,16), bad, [], [])


def test_preview_is_stereo_clocked_and_does_not_count_silence():
    q = np.arange(17)*.4
    x = np.zeros((102400,2),dtype=np.float32)
    assert preview_coverage(x,16000,q)["priority"]=="unrated"
    for t in (q[:-1]*16000).round().astype(int):
        x[t:t+400,0]=np.sin(np.arange(400)*.2)*.24
    x[:,1]=-x[:,0]
    copy=x.copy()
    result=preview_coverage(x,16000,q)
    assert result["active"]==list(range(1,16))
    assert result["body"]["observed"]==[]
    assert result["advisory_only"]
    np.testing.assert_array_equal(x,copy)
    with pytest.raises(ValueError):
        preview_coverage(x[:-2],16000,q)
    with pytest.raises(ValueError):
        preview_coverage(x,16000,np.array([0.,1.,.2]))
    with pytest.raises(ValueError):
        preview_coverage(x[:,0],16000,q)


def test_review_pair_skips_separator_and_checks_clock(monkeypatch):
    from tools.review_source_pulses import review_request
    import soundfile as sf
    from superdj import history

    q = np.arange(17)*6400
    buf=io.BytesIO()
    sf.write(buf,np.zeros((int(q[-1]),2),dtype=np.float32),16000,format="WAV")
    real=sf.SoundFile
    monkeypatch.setattr(history,"content_hash",lambda p: str(p))
    monkeypatch.setattr(sf,"info",lambda p:SimpleNamespace(frames=int(q[-1])))
    monkeypatch.setattr(sf,"SoundFile",lambda p:real(io.BytesIO(buf.getvalue())))
    def side(name,role):
        return dict(role=role,source=name,source_sha256=name,rate=16000,
                    beats_per_bar=4,quarter_frames=q.tolist())
    request=dict(outgoing=side("A","tail"),incoming=side("B","head"),
                 target_quarter_frames=q.tolist(),coverage_only=True)
    res=review_request(request)
    assert res["metrics"]["tail"]["priority"]==res["metrics"]["head"]["priority"]=="unrated"
    assert res["schema"]=="native-coverage-pair-v1" and res["advisory_only"]
    assert res["competition"]["advisory_only"]
    assert res["competition"]["paired_bass"]["band_hz"] == [35, 180]
    assert res["competition"]["head"]["signal"] == res["competition"]["tail"]["signal"] == "small"
    for deck in ("outgoing", "incoming"):
        accents = res[deck]["accents"]
        assert accents["advisory_only"] and len(accents["cells"]) == 64
        assert accents["cells"][0]["contrast"] is None
        assert accents["cells"][4]["stronger"] == [False]*5
    with pytest.raises(ValueError):
        review_request(dict(request,target_quarter_frames=q[:-1].tolist()))
    with pytest.raises(ValueError):
        review_request(dict(request,coverage_only=1))
    with pytest.raises(ValueError):
        review_request(dict(request,section_search={}))
    with pytest.raises(ValueError):
        review_request(dict(request,outgoing=dict(request["outgoing"],coverage_only=True)))
    with pytest.raises(ValueError):
        review_request(dict(request["outgoing"],coverage_only=True,drums="A"))
    assert "rhythmic_intervals" not in res["outgoing"]
    with_intervals = review_request(dict(request, outgoing=dict(
        request["outgoing"], rhythmic_intervals=True)))
    assert with_intervals["metrics"] == res["metrics"]
    assert "rhythmic_intervals" not in with_intervals["incoming"]
    timing = with_intervals["outgoing"]["rhythmic_intervals"]
    assert timing["advisory_only"] and not timing["links"]
    assert len(timing["cells"]) == 64
    assert "difference" not in timing
    both = review_request(dict(request, outgoing=dict(
        request["outgoing"], rhythmic_intervals=True, stereo_intervals=True)))
    assert both["metrics"] == res["metrics"]
    report = both["outgoing"]["rhythmic_intervals"]
    assert not report["agreement"]["repeated_slots"]
    assert not report["difference"]["links"]
    from superdj.pulse_clock import subdivision_guides
    real_ticks = subdivision_guides(q).tolist()
    real_ticks[2] -= 3
    precise = dict(request["outgoing"], rhythmic_intervals=True, subdivision_frames=real_ticks)
    ans = review_request(dict(request, outgoing=precise))["outgoing"]
    assert ans["subdivision_frames"] == real_ticks
    assert [c["guide"] for c in ans["rhythmic_intervals"]["cells"]] == real_ticks
    with pytest.raises(ValueError):
        review_request(dict(request, outgoing=dict(precise, rhythmic_intervals=False)))
    with pytest.raises(ValueError):
        review_request(dict(request, target_subdivision_frames=real_ticks))
    for extra in (dict(rhythmic_intervals=True), dict(coverage_only=True, rhythmic_intervals=1),
                  dict(coverage_only=True, stereo_intervals=True),
                  dict(coverage_only=True, rhythmic_intervals=True, stereo_intervals=1)):
        with pytest.raises(ValueError):
            review_request(dict(request["outgoing"], **extra))
    assert "repeated_changes" not in res["outgoing"]
    optional = dict(request["outgoing"], coverage_only=True, repeated_changes=True,
                    subdivision_frames=real_ticks)
    changes = review_request(optional)
    assert changes["repeated_changes"]["advisory_only"]
    assert changes["repeated_changes"]["examined"] == 64
    assert changes["repeated_changes"]["cells"] == []
    assert "borders" not in changes["repeated_changes"] and "bass_taps" not in changes
    extended = review_request(dict(optional, inspect_borders=True, bass_taps=True))
    assert extended["repeated_changes"].pop("borders") == []
    taps = extended.pop("bass_taps")
    assert taps["examined"] == 64 and taps["advisory_only"]
    assert taps["cells"] == taps["bass_phase"] == taps["unassigned"] == []
    assert extended == changes
    scan = dict(quarter_frames=optional["quarter_frames"][:-1])
    preview = review_request(dict(optional, texture_reference=scan))
    texture = preview.pop("texture_reference")
    assert texture["advisory_only"] and not texture["reference_bars"]
    assert texture["cells"] == texture["templates"] == []
    assert texture["drift"]["advisory_only"] and not texture["drift"]["review_tempo"]
    assert preview == changes
    checked = review_request(dict(optional, texture_reference=dict(scan, verify=True),
                                  repeated_spacing=True, review_phase=True))
    for selection in (checked["texture_reference"], checked["phase_review"]["other_texture"]):
        assert selection["verified_only"] and not selection["withheld"]
    with pytest.raises(ValueError):
        review_request(dict(optional, texture_reference=dict(scan, verify=1)))
    tested = review_request(dict(optional, sample_search={"slots": [0, 7]}))
    samples = tested.pop("sample_search")
    assert samples["advisory_only"] and samples["skipped"] == [0]
    assert len(samples["cells"]) == 1 and samples["cells"][0]["slot"] == 7
    assert not samples["cells"][0]["events"] and tested == changes
    for invalid in (False, None, {"slots": True}, {"slots": [-1]}, {"verify": 1}, {"times": []}):
        with pytest.raises(ValueError):
            review_request(dict(optional, sample_search=invalid))
    local = review_request(dict(optional, local_rises=True))
    rises = local.pop("local_rises")
    assert rises["advisory_only"] and not rises["cells"]
    assert rises["skipped"] == [0] and rises["examined"] == 63
    assert local == changes
    more = review_request(dict(optional, local_rises=True, verify_rises=True))
    assert more.pop("local_rises") == rises
    assert more == changes
    spaced = review_request(dict(optional, repeated_spacing=True))
    spacing = spaced.pop("repeated_spacing")
    assert spacing["advisory_only"] and not spacing["links"]
    assert spacing["summary"]["status"] == "few_bars"
    assert spaced == changes
    phases = review_request(dict(optional, texture_reference=scan,
                                 repeated_spacing=True, review_phase=True))
    phase = phases.pop("phase_review")
    assert phase["advisory_only"] and not phase["review_tempo"] and not phase["conflicting_slots"]
    assert set(phase["components"]) == {"mid", "side"}
    assert phase["other_texture"]["component"] == "mid"
    assert phases.pop("texture_reference") == texture
    assert phases.pop("repeated_spacing") == spacing and phases == changes
    for extra in [dict(review_phase=1), dict(review_phase=True, repeated_spacing=True),
                  dict(review_phase=True, texture_reference=scan)]:
        with pytest.raises(ValueError):
            review_request(dict(optional, **extra))
    both = review_request(dict(optional, texture_reference=scan, bass_taps=True))
    summary = both.pop("companion_offsets")
    assert summary["advisory_only"] and not summary["cells"] and not summary["skipped"]
    assert both.pop("texture_reference") == texture and both.pop("bass_taps") == taps
    assert both == changes
    for invalid in (None, {}, dict(scan, invalid=1), dict(scan, step=False)):
        with pytest.raises(ValueError):
            review_request(dict(optional, texture_reference=invalid))
    for extra in (dict(inspect_borders=1), dict(inspect_borders=True, repeated_changes=False),
                  dict(bass_taps="true"), dict(local_rises=1), dict(local_rises=None),
                  dict(verify_rises=True), dict(local_rises=True, verify_rises=1),
                  dict(repeated_spacing=1), dict(repeated_spacing=None)):
        with pytest.raises(ValueError):
            review_request(dict(optional, **extra))
    assert changes["subdivision_frames"] == real_ticks
    assert changes["metrics"] == res["outgoing"]["metrics"]
    with pytest.raises(ValueError):
        review_request(dict(optional, repeated_changes=1))
    assert "bass_preview" not in res
    out = review_request(dict(request, bass_preview={"style": "default", "level_db": [0., -2.]}))
    assert out["bass_preview"]["advisory_only"] and out["bass_preview"]["spans"] == []
    assert out["metrics"] == res["metrics"]
    assert out["competition"] == res["competition"]
    trials = review_request(dict(request, bass_preview={"compare_handoffs": True}))
    assert trials["bass_preview"]["comparison"]["meter"] == request["outgoing"]["beats_per_bar"]
    for extra in (dict(bass_preview={"compare_handoffs": 1}), dict(bass_preview=True), dict(bass_preview=None), dict(bass_preview={"ignore": 1}),
                  dict(bass_preview={}, coverage_only=False)):
        with pytest.raises(ValueError):
            review_request(dict(request, **extra))
    with pytest.raises(ValueError):
        review_request(dict(request["outgoing"], coverage_only=True, bass_preview={}))
