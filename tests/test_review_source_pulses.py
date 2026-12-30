import json

import numpy as np
import pytest
import soundfile as sf

from superdj.history import content_hash
from tools.review_source_pulses import review, _native


def test_native_region_and_layer_are_bound_to_files(tmp_path):
    rate=16000
    src=tmp_path/"source.wav"
    stem=tmp_path/"drums.wav"
    grid=np.asarray([32000,40000,48000,56000])
    x=np.zeros((70000,2),dtype=np.float32)
    rng=np.random.default_rng(4322)
    measured=[]
    for i in range(12):
        if i==8:
            continue
        n=32000+i*2000-50+i
        measured.append(n)
        x[n:n+500]=rng.normal(0,.15,(500,2))
    for path,gain in [(src,.5),(stem,.7)]:
        sf.write(path,x*gain,rate,subtype="FLOAT")
    spec=dict(source=src,drums=stem,source_sha256=content_hash(src),
              drums_sha256=content_hash(stem),quarter_frames=grid.tolist(),
              role="head",beats_per_bar=3,rate=rate)
    report=json.loads(json.dumps(review(spec),default=_native,allow_nan=False))
    assert "attack_review" not in report
    assert "control_preview" not in report
    assert "fading_repeats" not in report
    checked = review({**spec, "attack_review": True})
    assert "layer_audit" not in report
    assert checked["fading_repeats"]["advisory_only"]
    assert checked["fading_repeats"]["start"] == report["contexts"][0]["start"]
    assert not checked["fading_repeats"]["details"]
    assert checked["layer_audit"]["advisory_only"]
    assert checked["layer_audit"]["contexts"]
    assert all(v["frame"] is None for v in checked["layer_audit"]["measurements"])
    assert checked["attack_review"]["advisory_only"]
    assert checked["attack_review"]["per_subdivision"] == [0]*4
    preview = checked["control_preview"]
    assert preview["contexts"] == 1 and not preview["selected"]
    assert preview["advisory_only"] and not preview["playback_changed"]
    assert preview["source_frames"] == list(range(32000, 56001, 2000))
    assert checked["points"] == report["points"]
    assert checked["metrics"] == report["metrics"]
    assert checked["spacing"] == report["spacing"]
    assert report["sharp_timing"] is None
    assert report["consensus"] is None and report["relative_timing"] is None
    assert review({**spec, "relative_review":True})["relative_timing"]["status"]=="insufficient_contexts"
    assert report["contexts"][0]["start"]==16000
    assert report["metrics"]["observed_per_subdivision"]==[2,3,3,3]
    assert report["metrics"]["missing_quarters"]==[3]
    assert [r["frame"] for r in report["points"] if r["frame"] is not None]==measured
    assert report["points"][0]["offset_us"]==-3125
    for patch in (dict(attack_review=1), dict(attack_review=True, coverage_only=True),
                  dict(sharp_review=1),dict(relative_review=1),dict(drums=src),dict(source_sha256="wrong"),
                  dict(rate=48000),dict(drums_sha256="wrong")):
        with pytest.raises(ValueError):
            review({**spec,**patch})


def test_consensus_input_is_one_source_with_different_crops(tmp_path):
    rate=48000
    path=tmp_path/"source.wav"
    x=np.zeros((9*rate,2),dtype=np.float32)
    pos=4*rate+209
    x[pos:pos+1000]=np.random.default_rng(538).normal(0,.12,(1000,2))
    sf.write(path,x,rate,subtype="FLOAT")
    spec=dict(source=path,source_sha256=content_hash(path),quarter_frames=[4*rate,4*rate+24000],
              role="tail",beats_per_bar=4,rate=rate)
    report=review(spec,separate=lambda y,dev:y*.7)
    assert len(report["contexts"])==5
    assert report["points"][0]["frame"]==pos
    assert report["points"][0]["votes"]==5
    assert "attack_support" not in report
    checked = review(dict(spec, phase_probe=True, attack_review=True),
                     separate=lambda y, dev: y*.7)
    support = checked["attack_support"]
    assert support["source_pcm_sha256"] == checked["contexts"][0]["source_pcm_sha256"]
    assert support["drums_pcm_sha256"] == checked["contexts"][0]["drums_pcm_sha256"]
    assert support["items"][0] == [0, "primary", pos, None]
    assert checked["points"] == report["points"]
    assert report["metrics"]["observed_per_subdivision"]==[1,0,0,0]


def test_instrumental_note_at_short_intro_never_becomes_a_drum(tmp_path):
    rate=48000
    path=tmp_path/"intro.wav"
    x=np.zeros((rate,2),dtype=np.float32)
    first=round(.180*rate)
    pos=first+33
    x[pos:pos+18000]=(.22*np.sin(np.arange(18000)*2*np.pi*72/rate+.1))[:,None]
    sf.write(path,x,rate,subtype="FLOAT")
    spec=dict(source=path,source_sha256=content_hash(path),quarter_frames=[first,first+24000],
              role="head",beats_per_bar=4,rate=rate,instrumental_views=True)
    def isolate(y,dev,*,views):
        return {name:(y*.87 if name=='bass' else np.zeros_like(y)) for name in views}
    report=review(spec,separate=isolate)
    observed=report["instrumental_views"]["bass"]["consensus"]
    assert len(report["contexts"])==5
    assert observed[0]["frame"]==pos and observed[0]["votes"]==5
    assert report["metrics"]["observed_per_subdivision"]==[0,0,0,0]
    assert report["points"][0]["frame"] is None
    assert report["rhythm"]["points"][0]["kind"] == "bass"
    assert report["rhythm"]["points"][0]["frame"] == pos
    assert report["rhythm"]["evidence_per_division"]["drums"] == [0]*4
    assert report["spacing"]["measured"] == 0
    assert report["spacing"]["clock"] == "source_grid"


def test_relative_timing_does_not_promote_a_missing_beat(tmp_path):
    rate = 48000
    path = tmp_path / "source.wav"
    first = 4*rate
    step = rate//2
    x = np.zeros((10*rate, 2), dtype="float32")
    t = np.arange(3900)/rate
    audio = np.random.default_rng(59).normal(0, .13, (len(t), 2))*np.exp(-t[:, None]/.039)
    original, repeated = first-420, first+2*step+852
    for pos in (original, repeated):
        x[pos:pos+len(t)] = audio
    sf.write(path, x, rate, subtype="FLOAT")
    spec = dict(source=path, source_sha256=content_hash(path),
                quarter_frames=[first+i*step for i in range(5)],
                role="tail", beats_per_bar=4, rate=rate, relative_review=True, sharp_review=True)

    def separate(y, device):
        z = y.copy()
        nz = np.flatnonzero(z[:, 0])
        z[nz[0]+step:] = 0
        return z

    report = review(spec, separate=separate)
    assert report["sharp_timing"] == dict(status="measured", cells=[])
    relative = report["relative_timing"]
    assert relative["status"] == "measured"
    assert report["points"][0]["frame"] == original
    assert report["points"][8]["frame"] is None
    cell = next(m for m in relative["cells"] if m["slot"] == 8)
    assert cell["relative_frame"] == repeated and cell["status"] == "relative"
    assert 3 in report["metrics"]["missing_quarters"]



def test_forecast_runs_both_actual_analyses_before_inspecting_control_changes(tmp_path, monkeypatch):
    from tools import review_local_separator
    from tools.review_source_pulses import review_request

    rate = 48000
    rng = np.random.default_rng(411)
    args = dict(target_quarter_frames=[170, 24170])
    for key, role, meter, offset in (("outgoing", "tail", 3, 92), ("incoming", "head", 4, -71)):
        samples = np.zeros((9*rate, 2), dtype="f")
        for slot in (0, 1, 3):
            start = 4*rate+slot*6000+offset
            samples[start:start+1600] = rng.normal(0, .13, (1600, 2))
        path = tmp_path / (key+".wav")
        sf.write(path, samples, rate, subtype="FLOAT")
        args[key] = dict(source=path, rate=rate, role=role, beats_per_bar=meter,
                         quarter_frames=[4*rate, 4*rate+24000], source_sha256=content_hash(path),
                         phase_probe=True, attack_review=True)
    monkeypatch.setattr(review_local_separator, "isolate_for_review", lambda x, devices: x*.7)
    result = review_request(args)
    check = result["forecast"]["control_timing"]
    assert check["probe_complete"] and check["advisory_only"]
    assert not check["guarded"]["playback_changed"]
    assert check["observations"]["b_minus_a"]["phases"][2] is None
    assert check["slots"] == result["metrics"]["slots"] == 4
    assert result["outgoing"]["beats_per_bar"] == 3 and result["incoming"]["beats_per_bar"] == 4
