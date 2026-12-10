"""An explicit master filter bypass retains PCM phase and never removes its input."""
import hashlib
from pathlib import Path
from types import SimpleNamespace
import importlib.util
import numpy as np
import pyloudnorm as pyln
import pytest
import soundfile as sf
from superdj import stream_master as sm
from superdj.integrity import verify_master_rhythm


def signal_fixture(tmp_path):
    rate = 8000
    samples = np.zeros((4 * rate, 2))
    rng = np.random.default_rng(72)
    for second in (1, 2):
        pulse = rng.normal(0, .12, 640) * np.exp(-np.arange(640) / 110)
        samples[second * rate:second * rate + len(pulse)] = pulse[:, None]
    source = tmp_path / "premix.wav"
    sf.write(source, samples, rate, subtype="FLOAT")
    samples, _ = sf.read(source, dtype="float64", always_2d=True)
    tracks = []
    for identity, role, second in (("a", "tail", 1.), ("b", "head", 2.)):
        audit = dict(maximum_measured_drift_seconds=.0030000000000001137,
                     measured=[dict(role=role, grid_output_seconds=second,
                                    delay_seconds=.0030000000000001137)])
        tracks.append(dict(id=identity, set_start_seconds=0.,
                           warp=dict(post_render_transient_audit=dict(final=audit))))
    rendered = dict(tracks=tracks, transitions=[dict(
        tempo_technique="shared_phase_sync", **{"from": "a", "to": "b"},
        set_start_frame=0, set_end_frame=len(samples))])
    backend = SimpleNamespace(pyln=pyln, soft_clip=lambda value, ceiling: value,
                              _measure_lra=lambda audio, rate: None)
    return source, samples, rate, rendered, backend


def test_explicit_bypass_preserves_exact_boundary_attacks_and_input(tmp_path, monkeypatch):
    source, samples, rate, rendered, backend = signal_fixture(tmp_path)
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    monkeypatch.setattr(sm, "_validate_backend", lambda module: None)
    output = tmp_path / "master.wav"
    report, resources = sm.master(
        source, output, backend,
        target_lufs=pyln.Meter(rate).integrated_loudness(samples),
        scratch=tmp_path, block=4093, seed=81, bypass_highpass=True)
    assert source.is_file() and hashlib.sha256(source.read_bytes()).hexdigest() == before
    assert resources["highpass_bypassed"] is True
    assert report["gain_applied"] == pytest.approx(0., abs=1e-12)
    assert sf.info(output).subtype == "PCM_24"
    checked = verify_master_rhythm(source, output, rendered)
    assert checked["verified"]
    assert checked["transitions"][0]["maximum_additional_delay_seconds"] == 0
    # Independent whole-array TPDF and quantization reference.
    noise = np.random.default_rng(81)
    dither = (noise.uniform(-.5, .5, samples.shape) +
              noise.uniform(-.5, .5, samples.shape)) / 2**23
    expected = tmp_path / "expected.wav"
    sf.write(expected, samples + dither, rate, subtype="PCM_24")
    assert np.array_equal(sf.read(output)[0], sf.read(expected)[0])


def test_default_master_matches_pre_fix_full_pcm(tmp_path, monkeypatch):
    """Run an optional local pre-fix reference, never synthesize a new baseline."""
    import os
    baseline_path = os.environ.get("SUPERDJ_MASTER_BASELINE")
    if not baseline_path:
        pytest.skip("Provide the saved pre-fix module for the local blocking-fix regression")
    spec = importlib.util.spec_from_file_location(
        "superdj._master_phase_baseline", Path(baseline_path))
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    source, samples, rate, _, backend = signal_fixture(tmp_path)
    monkeypatch.setattr(sm, "_validate_backend", lambda module: None)
    monkeypatch.setattr(baseline, "_validate_backend", lambda module: None)
    kwargs = dict(target_lufs=pyln.Meter(rate).integrated_loudness(samples),
                  scratch=tmp_path, block=4093, seed=81)
    baseline.master(source, tmp_path / "before.wav", backend, **kwargs)
    _, resources = sm.master(source, tmp_path / "after.wav", backend, **kwargs)
    assert resources["highpass_bypassed"] is False
    assert np.array_equal(sf.read(tmp_path / "before.wav")[0],
                          sf.read(tmp_path / "after.wav")[0])
    assert source.exists()


@pytest.mark.parametrize("value", [1, "true", None])
def test_bypass_requires_explicit_boolean_before_writing(tmp_path, value):
    output = tmp_path / "existing.wav"
    output.write_bytes(b"previous output")
    with pytest.raises(ValueError, match="explicit boolean"):
        sm.master(tmp_path / "missing.wav", output, SimpleNamespace(),
                  scratch=tmp_path, bypass_highpass=value)
    assert output.read_bytes() == b"previous output"


def test_adapter_propagates_bypass_and_refuses_unsupported_upstream_mode(tmp_path, monkeypatch):
    from superdj import adapters, resources
    source = tmp_path / "premix.wav"
    sf.write(source, np.zeros((8000, 2)), 8000, subtype="FLOAT")
    policy = dict(mode="bounded", temporary_pcm_bytes_estimate=0)
    monkeypatch.setattr(resources, "admit_master", lambda *args, **kwargs: policy)
    monkeypatch.setattr(resources, "_disk",
                        lambda path: (tmp_path, "same", 1000 * 1024**3))
    monkeypatch.setattr(adapters, "checkout_info", lambda *args: {})
    seen = []
    monkeypatch.setattr(adapters, "run_worker",
                        lambda job, *args: seen.append(job) or job)
    result = adapters.master_set(source, tmp_path / "master.wav", tmp_path,
                                 bitwize=tmp_path, bypass_highpass=True)
    assert result["bypass_highpass"] is True
    policy["mode"] = "upstream"
    with pytest.raises(ValueError, match="bounded master only"):
        adapters.master_set(source, tmp_path / "master.wav", tmp_path,
                            bitwize=tmp_path, bypass_highpass=True)
    assert len(seen) == 1
