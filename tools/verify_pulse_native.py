"""Verify the frozen experimental integration without changing an active project."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tools.verify_pulse_revisions import REFERENCE, checked

INDEX = REFERENCE / "pulse-native-hooks.json"
INDEX_SHA256 = "3027aee8fe109e771cb8141e2556ac03ed646164e658ca864421e38b10718063"


def manifest():
    data = json.loads(checked(INDEX, INDEX_SHA256))
    checked(REFERENCE / data["patch"], data["patch_sha256"])
    return data


def verify_tree(entry, directory):
    """Check all expected files even if Git reports a clean worktree."""
    root = directory.resolve(strict=True)
    for name, digest in entry["files"].items():
        path = root / name
        if path.resolve(strict=True) != path or not path.is_relative_to(root):
            raise ValueError(f"Unexpected path for {name}")
        content = checked(path, digest)
        if path.suffix == ".py":
            compile(content, name, "exec")
        elif path.suffix == ".json":
            json.loads(content)
    return len(entry["files"])


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", type=Path, help="Restored experimental worktree")
    args = parser.parse_args(argv)
    data = manifest()
    if args.tree is None:
        print(f"Verified the native index and patch for {data['engine']} + {data['overlay']}")
    else:
        count = verify_tree(data, args.tree)
        print(f"Verified {count} files in the restored experimental worktree")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
