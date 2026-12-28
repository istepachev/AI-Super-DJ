"""The experimental call sites must remain available outside the shipping render path."""
import hashlib

import pytest

from tools import verify_pulse_native as native


def test_native_manifest_and_patch(capsys):
    record = native.manifest()
    assert record["format"] == 1
    assert record["engine"] == "d5ee500f7f1a24f8a996e6cd3df20c213d0232c4"
    assert record["overlay"] == "94b6c3db53eb0a1061657e817863a09197fb2e5c"
    names = set(record["files"])
    assert len(names) == 215
    assert len({n for n in names if n.startswith("tests/")}) == 95
    assert len(record["copy"]) == len(set(record["copy"])) == 201
    assert set(record["copy"]) <= names
    patch = (native.REFERENCE / record["patch"]).read_text(encoding="utf-8")
    headers = [line.split() for line in patch.splitlines() if line.startswith("diff --git ")]
    touched = {row[2][2:] for row in headers}
    assert len(touched) == len(headers) == 58
    assert all(row[2][2:] == row[3][2:] for row in headers)
    assert {"superdj/analysis.py", "superdj/render.py", "superdj/sync.py"} <= touched <= names
    assert native.run([]) == 0
    assert record["engine"] in capsys.readouterr().out


def test_native_patch_cannot_drift(tmp_path, monkeypatch):
    record = native.manifest()
    monkeypatch.setattr(native, "REFERENCE", tmp_path)
    (tmp_path / record["patch"]).write_bytes(b"partial")
    with pytest.raises(ValueError, match="Content differs"):
        native.manifest()


@pytest.mark.parametrize("difference", [b"", b"\n", b" ", b"pass\n"])
def test_verify_tree_preserves_terminal_newlines(tmp_path, difference):
    expected = b"pass\n\n"
    path = tmp_path / "module.py"
    entry = {"files": {path.name: hashlib.sha256(expected).hexdigest()}}
    path.write_bytes(b"pass\r\n\r\n")
    assert native.verify_tree(entry, tmp_path) == 1
    path.write_bytes(expected[:-1] if not difference else expected + difference)
    with pytest.raises(ValueError, match="Content differs"):
        native.verify_tree(entry, tmp_path)


def test_refuse_missing_or_escaped_native_input(tmp_path):
    root = tmp_path / "subtree"
    root.mkdir()
    sibling = tmp_path / "sibling.py"
    sibling.write_bytes(b"pass\n")
    with pytest.raises(ValueError, match="Unexpected path"):
        native.verify_tree({"files": {"../sibling.py": "0" * 64}}, root)
    with pytest.raises(FileNotFoundError):
        native.verify_tree({"files": {"absent.py": "0" * 64}}, root)
