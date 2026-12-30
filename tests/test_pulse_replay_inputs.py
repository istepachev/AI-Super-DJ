"""Frozen measurements without song data, paths or an external server."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import pytest

from tools import benchmark_landmarks as anchors
from tools import pulse_replay_inputs as inputs


def test_rebuild_every_r16_binding_from_portable_clocks(capsys):
    items = inputs.read_clocks()
    assert len(items) == 1705
    assert len({q["binding"] for q in items}) == len(items)
    assert len({q["source_sha256"] for q in items}) == 227
    assert sum(len(q["guides"]) for q in items) == 239284
    assert all("path" not in q for q in items)
    assert Counter(q["meter"] for q in items) == {3: 8, 4: 1697}
    assert inputs.run([]) == 0
    assert json.loads(capsys.readouterr().out)["audio_checked"] is False
    with pytest.raises(ValueError, match="unavailable"):
        inputs.bind(items, {})


def test_rebinding_validates_audio_once_per_distinct_file(tmp_path, monkeypatch):
    x = tmp_path / "source.raw"
    x.write_bytes(b"fixture")
    sha = hashlib.sha256(x.read_bytes()).hexdigest()
    rows = [{"window": f"w{i:04d}", "source_sha256": sha} for i in [3, 5]]
    called = []
    real = inputs.content_hash

    def track(path):
        called.append(path)
        return real(path)

    monkeypatch.setattr(inputs, "content_hash", track)
    with pytest.raises(ValueError, match="absolute"):
        inputs.bind(rows, {sha: x.name})
    new = inputs.bind(rows, {sha: str(x)})
    assert called == [x.resolve()]
    assert all("path" not in r for r in rows)
    assert [r["path"] for r in new] == [str(x.resolve())]*2
    x.write_bytes(b"other file")
    with pytest.raises(ValueError, match="Wrong audio"):
        inputs.bind(rows, {sha: str(x)})


def test_old_spacing_errors_remain_enumerated_even_after_detector_changes():
    raw = Path(anchors.__file__).with_name("pulse-spacing-failures-v1.json").read_bytes()
    data = raw.replace(b"\r\n", b"\n")
    assert hashlib.sha256(data).hexdigest() == "f1c6db6b779c2f0c199b1396ef4bb9d5cd49c59675ffa81f0ccf849ffb436e42"
    failed = json.loads(data)
    cases = {q["key"]: q for q in anchors.read_cases()}
    assert len({(key, n) for key, n, *_ in failed}) == len(failed) == 44
    assert Counter(x[2] for *_, attempts in failed for x in attempts) == {"absent": 229, "outer": 6}
    roles = set(anchors._interval_probes())
    for key, n, a, b, attempts in failed:
        assert cases[key]["intervals"][n][:2] == [a, b]
        assert all((probe[0], probe[1]) in roles for probe in attempts)
